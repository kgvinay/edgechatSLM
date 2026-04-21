import pytest

from edgechat.model.chat_template import apply_chat_template, extract_last_assistant_response
from edgechat.model.config import ChatTemplateConfig


class TestApplyChatTemplate:
    def test_multi_turn_conversation(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"},
        ]
        result = apply_chat_template(messages)
        assert "<|im_start|>system\nYou are helpful.<|im_end|>" in result
        assert "<|im_start|>user\nHello<|im_end|>" in result
        assert "<|im_start|>assistant\nHi there!<|im_end|>" in result
        assert "<|im_start|>assistant\n" in result

    def test_empty_system_message(self):
        messages = [
            {"role": "user", "content": "Hello"},
        ]
        result = apply_chat_template(messages)
        assert "<|im_start|>system" not in result
        assert "<|im_start|>user\nHello<|im_end|>" in result

    def test_add_generation_prompt(self):
        messages = [{"role": "user", "content": "Hello"}]
        result_with = apply_chat_template(messages, add_generation_prompt=True)
        result_without = apply_chat_template(messages, add_generation_prompt=False)
        assert result_with.endswith("<|im_start|>assistant\n")
        assert not result_without.endswith("<|im_start|>assistant\n")

    def test_invalid_role_raises(self):
        messages = [{"role": "invalid", "content": "test"}]
        with pytest.raises(ValueError, match="Unknown role"):
            apply_chat_template(messages)

    def test_custom_config(self):
        config = ChatTemplateConfig(
            system_start="[SYS]",
            system_end="[/SYS]",
            user_start="[USR]",
            user_end="[/USR]",
            assistant_start="[AST]",
            assistant_end="[/AST]",
        )
        messages = [{"role": "user", "content": "Hi"}]
        result = apply_chat_template(messages, config=config)
        assert "[USR]Hi[/USR]" in result


class TestExtractLastAssistantResponse:
    def test_extract_response(self):
        formatted = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\nHi there!<|im_end|>"
        result = extract_last_assistant_response(formatted)
        assert "Hi there!" in result

    def test_no_assistant_marker(self):
        result = extract_last_assistant_response("no assistant here")
        assert result == ""
