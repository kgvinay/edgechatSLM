from __future__ import annotations

from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizer

from edgechat.model.config import TokenizerConfig


def load_tokenizer(
    config: TokenizerConfig | None = None,
    tokenizer_path: str | None = None,
) -> PreTrainedTokenizer:
    if config is None:
        config = TokenizerConfig()

    if tokenizer_path is not None:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    else:
        tokenizer = _create_tokenizer_from_config(config)

    _ensure_special_tokens(tokenizer, config)
    return tokenizer


def _create_tokenizer_from_config(config: TokenizerConfig) -> PreTrainedTokenizer:
    from transformers import LlamaTokenizerFast

    placeholder_vocab_file = Path(__file__).parent / "data" / "placeholder_vocab.json"
    if placeholder_vocab_file.exists():
        tokenizer = LlamaTokenizerFast(str(placeholder_vocab_file))
    else:
        tokenizer = LlamaTokenizerFast.from_pretrained(
            "hf-internal-testing/llama-tokenizer",
            vocab_size=config.vocab_size,
        )

    tokenizer.model_max_length = 4096
    return tokenizer


def _ensure_special_tokens(tokenizer: PreTrainedTokenizer, config: TokenizerConfig) -> None:
    special_tokens_map: dict[str, str] = {}
    if config.special_tokens.get("bos_token"):
        special_tokens_map["bos_token"] = config.special_tokens["bos_token"]
    if config.special_tokens.get("eos_token"):
        special_tokens_map["eos_token"] = config.special_tokens["eos_token"]
    if config.special_tokens.get("pad_token"):
        special_tokens_map["pad_token"] = config.special_tokens["pad_token"]

    additional_special = []
    for key in ("im_start", "im_end"):
        if key in config.special_tokens:
            token = config.special_tokens[key]
            if token not in tokenizer.get_vocab():
                additional_special.append(token)

    if additional_special:
        special_tokens_map["additional_special_tokens"] = additional_special

    if special_tokens_map:
        tokenizer.add_special_tokens(special_tokens_map)


def verify_special_tokens(tokenizer: PreTrainedTokenizer, config: TokenizerConfig) -> list[str]:
    missing = []
    vocab = tokenizer.get_vocab()
    for key, token in config.special_tokens.items():
        if token not in vocab:
            missing.append(f"{key}: {token}")
    return missing


def tokenize_decode_roundtrip(tokenizer: PreTrainedTokenizer, text: str) -> str:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    decoded = tokenizer.decode(token_ids, skip_special_tokens=False)
    return decoded
