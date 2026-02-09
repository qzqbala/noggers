"""Simple OpenAI client wrapper exposing `generate(prompt)`.

Reads API key and optional model from environment variables:
- `LLM_API_KEY` (required to use this client)
- `LLM_OPENAI_MODEL` (default: 'gpt-4o-mini' or fallback 'gpt-4o')

This module purposely keeps calls minimal and returns the raw assistant content string.
"""
from __future__ import annotations

import os
from typing import Any

try:
    import openai
except Exception:
    openai = None


class OpenAIClient:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        if openai is None:
            raise RuntimeError("openai package is not installed. Install with: pip install openai")
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        if not self.api_key:
            raise ValueError("LLM_API_KEY not set in environment")
        openai.api_key = self.api_key
        self.model = model or os.environ.get("LLM_OPENAI_MODEL", "gpt-4o-mini")

    def generate(self, prompt: str) -> str:
        # Use Chat Completions API (compatibility across openai versions)
        resp = openai.ChatCompletion.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
            temperature=0.0,
        )
        # Extract assistant content
        choices = resp.get("choices") or []
        if not choices:
            return ""
        content = choices[0].get("message", {}).get("content", "")
        return content


__all__ = ["OpenAIClient"]
