from __future__ import annotations

from edgechat.model.config import ChatTemplateConfig


def apply_chat_template(
    messages: list[dict[str, str]],
    config: ChatTemplateConfig | None = None,
    add_generation_prompt: bool = True,
) -> str:
    if config is None:
        config = ChatTemplateConfig()

    role_delimiters: dict[str, tuple[str, str]] = {
        "system": (config.system_start, config.system_end),
        "user": (config.user_start, config.user_end),
        "assistant": (config.assistant_start, config.assistant_end),
    }

    parts: list[str] = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        if role not in role_delimiters:
            raise ValueError(f"Unknown role: {role}. Must be one of {list(role_delimiters.keys())}")
        start, end = role_delimiters[role]
        parts.append(f"{start}{content}{end}")

    if add_generation_prompt:
        parts.append(config.assistant_start)

    return "".join(parts)


def extract_last_assistant_response(formatted: str, config: ChatTemplateConfig | None = None) -> str:
    if config is None:
        config = ChatTemplateConfig()

    marker = config.assistant_start
    idx = formatted.rfind(marker)
    if idx == -1:
        return ""

    response = formatted[idx + len(marker) :]
    end_marker = config.assistant_end
    end_idx = response.find(end_marker)
    if end_idx != -1:
        response = response[:end_idx]

    return response.strip()
