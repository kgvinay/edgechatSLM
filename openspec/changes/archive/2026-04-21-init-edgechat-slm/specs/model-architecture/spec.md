## ADDED Requirements

### Requirement: Model configuration defines 1.5B decoder-only transformer with GQA-8, SwiGLU, RoPE, and FlashAttention-2
The system SHALL provide a Hydra/OmegaConf configuration file (`configs/model/1.5b_instruct.yaml`) that defines a decoder-only transformer with approximately 1.5 billion parameters. The config MUST specify: hidden_size=2048, num_hidden_layers=24, num_attention_heads=16, num_key_value_heads=8 (GQA with 2:1 ratio), intermediate_size=5632, max_position_embeddings, vocab_size (configurable: 32768, 65536, or 131072), rope_theta=10000, activation_type=swiglu, attention_backend=flash_attention_2, and norm_type=rms_norm.

#### Scenario: Load model config and verify parameter count
- **WHEN** the model config `1.5b_instruct.yaml` is loaded with vocab_size=32768
- **THEN** the resulting model architecture SHALL have approximately 1.15 billion parameters (within ±5% tolerance)
- **WHEN** loaded with vocab_size=131072
- **THEN** the architecture SHALL have approximately 1.35 billion parameters (within ±5% tolerance)

#### Scenario: Config validates against schema
- **WHEN** an invalid model config is loaded (e.g., missing required fields, vocab_size not in [32768, 65536, 131072])
- **THEN** the system SHALL raise a validation error identifying the missing or invalid fields

### Requirement: Model supports instruction-following chat template
The system SHALL define a chat template in the model config that structures multi-turn conversations with system, user, and assistant roles. The template MUST be compatible with HuggingFace's `apply_chat_template` interface.

#### Scenario: Format multi-turn conversation
- **WHEN** a sequence of chat messages with system/user/assistant roles is provided
- **THEN** the system SHALL format them into a single tokenizable string using the defined chat template with appropriate special tokens

#### Scenario: Handle empty system message
- **WHEN** a conversation has no system message
- **THEN** the chat template SHALL still produce a valid prompt string without error

### Requirement: FlashAttention-2 and Rotary Positional Embeddings
The system SHALL use FlashAttention-2 as the mandatory attention backend for inference and training efficiency. Rotary Positional Embeddings (RoPE) with configurable base frequency (theta) SHALL be applied to query and key projections. The modeling code MUST fall back to standard PyTorch attention when FlashAttention-2 is unavailable (e.g., CPU-only environments).

#### Scenario: FlashAttention-2 is used when available
- **WHEN** the model is run on a GPU with FlashAttention-2 support
- **THEN** attention computation SHALL use the FlashAttention-2 kernel via the `attention_backend=flash_attention_2` config

#### Scenario: Fallback to standard attention on CPU
- **WHEN** the model is run in a CPU-only environment without FlashAttention-2
- **THEN** the system SHALL fall back to standard PyTorch SDPA attention without error

#### Scenario: RoPE is applied to query and key projections
- **WHEN** the model processes an input sequence
- **THEN** Rotary Positional Embeddings with `rope_theta=10000` SHALL be applied to Q and K tensors before the attention computation

### Requirement: SwiGLU activation in feed-forward layers
The system SHALL use SwiGLU (Swish-Gated Linear Unit) as the activation function in all feed-forward layers. Each FFN layer SHALL consist of gate_proj, up_proj, and down_proj linear transformations with SiLU gating, yielding an effective intermediate dimension equal to `intermediate_size`.

#### Scenario: SwiGLU FFN computation
- **WHEN** a hidden state passes through an FFN layer
- **THEN** the output SHALL be computed as `down_proj(SiLU(gate_proj(x)) * up_proj(x))` where gate_proj and up_proj map from hidden_size to intermediate_size and down_proj maps from intermediate_size to hidden_size

### Requirement: Weight initialization for pre-training and fine-tuning
The system SHALL support initializing model weights from scratch (random init) and from a pre-trained checkpoint. Weight loading MUST validate shape compatibility and report mismatches.

#### Scenario: Initialize from random weights
- **WHEN** a new model is created with no checkpoint path
- **THEN** all weights SHALL be initialized using the configured initialization scheme (default: truncated normal for linear layers, ones for biases, ones for layer norms)

#### Scenario: Load from pre-trained checkpoint
- **WHEN** a valid checkpoint path is provided
- **THEN** the system SHALL load all weights matching the model architecture and report any missing or unexpected keys

#### Scenario: Checkpoint shape mismatch
- **WHEN** a checkpoint contains tensors with shapes incompatible with the model architecture
- **THEN** the system SHALL raise an error listing all mismatched tensor names and their expected vs. actual shapes

### Requirement: Tokenizer configuration with configurable vocabulary size
The system SHALL provide a BPE tokenizer config derived from a Llama-style vocabulary. The tokenizer MUST support configurable vocabulary sizes (32768, 65536, or 131072) matching the model config, with special tokens for chat boundaries (`<|im_start|>`, `<|im_end|>`, pad, eos, bos). Each vocab variant SHALL be selectable via Hydra config override.

#### Scenario: Tokenize and decode roundtrip
- **WHEN** a text string is tokenized and then decoded
- **THEN** the output SHALL match the original input exactly

#### Scenario: Special tokens present in vocabulary
- **WHEN** the tokenizer is loaded
- **THEN** it SHALL contain entries for `<|im_start|>`, `<|im_end|>`, `<|pad|>`, `<|eos|>`, and `<|bos|>`

#### Scenario: Load tokenizer with different vocab sizes
- **WHEN** a tokenizer is loaded with `vocab_size=32768`
- **THEN** the vocabulary SHALL contain exactly 32768 entries including special tokens
- **WHEN** loaded with `vocab_size=131072`
- **THEN** the vocabulary SHALL contain exactly 131072 entries including special tokens