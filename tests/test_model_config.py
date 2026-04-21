import pytest
from pydantic import ValidationError

from edgechat.model.config import (
    ActivationType,
    ArchitectureConfig,
    AttentionBackend,
    ModelConfig,
    NormType,
    TokenizerConfig,
)


class TestArchitectureConfig:
    def test_valid_default_config(self):
        config = ArchitectureConfig()
        assert config.hidden_size == 2048
        assert config.num_hidden_layers == 24
        assert config.num_attention_heads == 16
        assert config.num_key_value_heads == 8
        assert config.intermediate_size == 5632
        assert config.attention_backend == AttentionBackend.FLASH_ATTENTION_2
        assert config.activation == ActivationType.SWIGLU
        assert config.norm_type == NormType.RMS_NORM

    def test_gqa_validation_passes(self):
        config = ArchitectureConfig(num_attention_heads=16, num_key_value_heads=8)
        assert config.num_attention_groups == 2

    def test_gqa_validation_fails_indivisible(self):
        with pytest.raises(ValidationError, match="divisible"):
            ArchitectureConfig(num_attention_heads=16, num_key_value_heads=7)

    def test_head_dim_property(self):
        config = ArchitectureConfig()
        assert config.head_dim == 128

    def test_hidden_size_not_divisible_by_heads(self):
        with pytest.raises(ValidationError, match="divisible"):
            ArchitectureConfig(hidden_size=2049, num_attention_heads=16)

    def test_vocab_size_valid_options(self):
        for vs in (32768, 65536, 131072):
            config = ArchitectureConfig(vocab_size=vs)
            assert config.vocab_size == vs

    def test_vocab_size_invalid(self):
        with pytest.raises(ValidationError):
            ArchitectureConfig(vocab_size=12345)

    def test_parameter_count(self):
        config = ArchitectureConfig()
        model_config = ModelConfig(architecture=config, tokenizer=TokenizerConfig(vocab_size=config.vocab_size))
        param_count = model_config.count_parameters()
        assert param_count > 0
        assert abs(param_count - 1.15e9) / 1.15e9 < 0.15, f"Expected ~1.15B params, got {param_count}"


class TestModelConfig:
    def test_vocab_consistency_validation(self):
        with pytest.raises(ValidationError, match="vocab_size"):
            ModelConfig(
                architecture=ArchitectureConfig(vocab_size=32768),
                tokenizer=TokenizerConfig(vocab_size=131072),
            )

    def test_valid_full_config(self):
        config = ModelConfig()
        assert config.name == "edgechat-1.5b-instruct"
        assert config.architecture.vocab_size == config.tokenizer.vocab_size
