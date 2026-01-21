import logging
import os
import random

import google.generativeai as genai
from torch import Tensor

from .utils import images_to_pillow, temporary_env_var


class GeminiNode:

    @classmethod
    def INPUT_TYPES(cls):
        seed = random.randint(1, 2**31)

        return {
            "required": {
                "images": ("IMAGE", {"list": True}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "model": (
                    [
                        "gemma-3-12b-it",
                        "gemma-3-27b-it",
                        "gemini-2.0-flash-lite-001",
                        "gemini-2.0-flash-001",
                        "gemini-2.5-flash",
                        "gemini-2.5-pro",
                        "gemini-flash-latest",
                        "gemini-flash-lite-latest",
                        "gemini-3-flash-preview",
                        "gemini-3-pro-preview",
                    ],
                    {"default": "gemini-2.5-flash"}
                ),
                "response_type": (["text", "json"],),
                "safety_settings": (
                    [
                        "BLOCK_NONE",
                        "BLOCK_ONLY_HIGH",
                        "BLOCK_MEDIUM_AND_ABOVE"
                    ],
                ),
            },
            "optional": {
                "system_instruction": ("STRING", {"default": "", "multiline": True}),
                "api_key": ("STRING", {}),
                "proxy": ("STRING", {}),
                "error_fallback_value": ("STRING", {"lazy": True}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0, "max": 2, "step": 0.05}),
                "max_output_tokens": ("INT", {"default": 0, "min": 0, "max": 1048576, "step": 1}),
                "seed": ("INT", {"default": seed, "min": 0, "max": 2**31, "step": 1}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "ask_gemini"

    CATEGORY = "Gemini"

    def __init__(self):
        self.text_output: str | None = None

    def ask_gemini(self, **kwargs):
        return (
            (
                kwargs["error_fallback_value"]
                if self.text_output is None
                else self.text_output
            ),
        )

    def check_lazy_status(
        self,
        images: Tensor | list[Tensor],
        prompt: str,
        model: str,
        response_type: str,
        safety_settings: str,
        system_instruction: str | None = None,
        api_key: str | None = None,
        proxy: str | None = None,
        error_fallback_value: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        **kwargs,
    ):
        self.text_output = None

        if not system_instruction:
            system_instruction = None

        images_to_send = images_to_pillow(images) if images is not None else []

        if "GOOGLE_API_KEY" in os.environ and not api_key:
            genai.configure(transport="rest")
        else:
            genai.configure(api_key=api_key, transport="rest")

        model = genai.GenerativeModel(
            model,
            safety_settings=safety_settings,
            system_instruction=system_instruction,
        )

        generation_config = genai.GenerationConfig(
            response_mime_type=(
                "application/json" if response_type == "json" else "text/plain"
            )
        )

        if temperature is not None:
            generation_config.temperature = temperature

        if max_output_tokens is not None and max_output_tokens > 0:
            generation_config.max_output_tokens = max_output_tokens

        try:
            with temporary_env_var("HTTP_PROXY", proxy), temporary_env_var(
                "HTTPS_PROXY", proxy
            ):
                response = model.generate_content(
                    [prompt, *images_to_send], generation_config=generation_config
                )
            self.text_output = response.text
        except Exception:
            if error_fallback_value is not None:
                logging.getLogger("ComfyUI-Gemini").debug(
                    "[ComfyUI-Gemini] Exception occurred:", exc_info=True
                )
                return ["error_fallback_value"]
            if error_fallback_value == "":
                raise

        return []


NODE_CLASS_MAPPINGS = {
    "Ask_Gemini": GeminiNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Ask_Gemini": "Ask Gemini",
}
