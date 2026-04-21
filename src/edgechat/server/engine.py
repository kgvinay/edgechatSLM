from __future__ import annotations

from typing import TYPE_CHECKING

from edgechat.observability.logging import get_logger
from edgechat.observability.tracing import trace_span

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = get_logger("edgechat.server.engine")

_engine: InferenceEngine | None = None


class InferenceEngine:
    def __init__(
        self,
        model_path: str,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 4096,
        max_num_seqs: int = 256,
        enable_prefix_caching: bool = True,
    ):
        self.model_path = model_path
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.max_num_seqs = max_num_seqs
        self.enable_prefix_caching = enable_prefix_caching
        self._llm = None

    def initialize(self) -> None:
        from vllm import LLM

        logger.info("initializing_vllm_engine", model_path=self.model_path)
        self._llm = LLM(
            model=self.model_path,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=self.max_model_len,
            max_num_seqs=self.max_num_seqs,
            enable_prefix_caching=self.enable_prefix_caching,
        )
        logger.info("vllm_engine_initialized")

    async def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: list[str] | None = None,
    ) -> str:
        with trace_span("generate", messages_count=len(messages)):
            from vllm import SamplingParams

            sampling_params = SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
            )

            prompt = self._format_messages(messages)
            outputs = self._llm.generate([prompt], sampling_params)
            return outputs[0].outputs[0].text

    async def generate_stream(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: list[str] | None = None,
    ) -> AsyncIterator[str]:
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )
        prompt = self._format_messages(messages)

        results_generator = self._llm.generate(prompt, sampling_params)

        async def _async_stream():
            for request_output in results_generator:
                for output in request_output.outputs:
                    for token in output.token_ids:
                        yield self._llm.get_tokenizer().decode([token])

        return _async_stream()

    def _format_messages(self, messages: list[dict[str, str]]) -> str:
        parts = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)


def get_engine() -> InferenceEngine:
    global _engine
    if _engine is None:
        raise RuntimeError("Inference engine not initialized. Call init_engine() first.")
    return _engine


def init_engine(
    model_path: str,
    gpu_memory_utilization: float = 0.90,
    max_model_len: int = 4096,
    max_num_seqs: int = 256,
    enable_prefix_caching: bool = True,
) -> InferenceEngine:
    global _engine
    _engine = InferenceEngine(
        model_path=model_path,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=enable_prefix_caching,
    )
    _engine.initialize()
    return _engine
