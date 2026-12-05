"""Optional LLM adapter (Anthropic Messages API over httpx, no extra SDK dependency).

The assistant works without an LLM: routing, grading and the extractive answerer are
deterministic. When LLM_PROVIDER=anthropic and ANTHROPIC_API_KEY are set, the LLM is used
to rewrite queries and to compose the final answer from the retrieved (already
permission-filtered) passages. The LLM never decides who may see what.
"""

from __future__ import annotations

import logging
import os

import httpx

from .config import Settings

logger = logging.getLogger("ska.llm")
API_URL = "https://api.anthropic.com/v1/messages"


class AnthropicLLM:
    def __init__(self, api_key: str, model: str):
        self._api_key, self._model = api_key, model

    def complete(self, system: str, user: str, max_tokens: int = 500) -> str | None:
        try:
            resp = httpx.post(
                API_URL,
                headers={
                    "x-api-key": self._api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self._model,
                    "max_tokens": max_tokens,
                    "temperature": 0,
                    "system": system,
                    "messages": [{"role": "user", "content": user}],
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            return "".join(b.get("text", "") for b in resp.json().get("content", [])).strip() or None
        except Exception as exc:  # network, quota, bad model name ... fall back to heuristics
            logger.warning("LLM call failed (%s); using deterministic fallback", type(exc).__name__)
            return None


def build_llm(settings: Settings) -> AnthropicLLM | None:
    if settings.llm_provider != "anthropic":
        return None
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        logger.warning("LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set; running without LLM")
        return None
    return AnthropicLLM(key, settings.llm_model)
