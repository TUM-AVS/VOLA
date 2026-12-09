"""Helpers for building the chat-format messages expected by the VLM tokenizer."""
from __future__ import annotations

from PIL import Image

from roadseg.constants import LLM_ROUTED_SYSTEM_PROMPT, build_user_prompt


def build_llm_routed_message(image: Image.Image, schema, ablate_prompt: bool = False) -> list[dict]:
    """Build the chat-format input fed to the VLM.

    The user turn carries one numbered question per attribute in ``schema``.
    ``ablate_prompt`` empties both the system and user text (image-only ablation).
    """
    sys_text = "" if ablate_prompt else LLM_ROUTED_SYSTEM_PROMPT
    user_text = "" if ablate_prompt else build_user_prompt(schema)
    user_content = [
        {"type": "text", "text": user_text},
        {"type": "image", "image": image},
    ]
    return [
        {"role": "system", "content": [{"type": "text", "text": sys_text}]},
        {"role": "user", "content": user_content},
    ]
