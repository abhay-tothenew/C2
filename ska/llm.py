"""Optional LLM adapters (Anthropic or Gemini) over httpx, no extra SDK dependency.

The assistant works without an LLM: routing, grading and the extractive answerer are
deterministic. When an LLM is configured, it is used to rewrite queries and to compose
the final answer from the retrieved (already permission-filtered) passages. The LLM
never decides who may see what.

Providers:
  LLM_PROVIDER=anthropic  and ANTHROPIC_API_KEY
  LLM_PROVIDER=gemini     and GEMINI_API_KEY
"""

from __future__ import annotations

import logging
import os
from typing import Protocol

import httpx

from .config import Settings

logger = logging.getLogger("ska.llm")
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class LLM(Protocol):
    def complete(self, system: str, user: str, max_tokens: int = 500) -> str | None: ...


class AnthropicLLM:
    def __init__(self, api_key: str, model: str):
        self._api_key, self._model = api_key, model

    def complete(self, system: str, user: str, max_tokens: int = 500) -> str | None:
        try:
            resp = httpx.post(
                ANTHROPIC_URL,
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


class GeminiLLM:
    def __init__(self, api_key: str, model: str):
        self._api_key, self._model = api_key, model

    def complete(self, system: str, user: str, max_tokens: int = 500) -> str | None:
        # Thinking tokens can consume a short budget (the rewrite allows only 60) and
        # return an empty answer. Disable them, and retry once if this model rejects that.
        text = self._generate(system, user, max_tokens, thinking=True)
        if text is None and self._last_status == 400:
            text = self._generate(system, user, max_tokens, thinking=False)
        return text

    def _generate(self, system: str, user: str, max_tokens: int, thinking: bool) -> str | None:
        self._last_status = None
        generation: dict = {"temperature": 0, "maxOutputTokens": max_tokens}
        if thinking:
            generation["thinkingConfig"] = {"thinkingBudget": 0}
        try:
            resp = httpx.post(
                GEMINI_URL.format(model=self._model),
                headers={"x-goog-api-key": self._api_key, "content-type": "application/json"},
                json={
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}],
                    "generationConfig": generation,
                },
                timeout=30.0,
            )
            self._last_status = resp.status_code
            resp.raise_for_status()
            return gemini_text(resp.json())
        except Exception as exc:  # network, quota, retired model ... fall back to heuristics
            if isinstance(exc, httpx.HTTPStatusError):
                self._last_status = exc.response.status_code
            # A 400 with thinking disabled is retried once without that option.
            if not (thinking and self._last_status == 400):
                logger.warning("LLM call failed (%s); using deterministic fallback", type(exc).__name__)
            return None


def gemini_text(payload: dict) -> str | None:
    """Join answer text from a generateContent response. Skip thought parts."""
    candidates = payload.get("candidates") or []
    if not candidates:
        return None
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(part.get("text", "") for part in parts if not part.get("thought")).strip()
    return text or None


def build_llm(settings: Settings) -> LLM | None:
    if settings.llm_provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            logger.warning("LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set; running without LLM")
            return None
        return AnthropicLLM(key, settings.llm_model)
    if settings.llm_provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            logger.warning("LLM_PROVIDER=gemini but GEMINI_API_KEY is not set; running without LLM")
            return None
        return GeminiLLM(key, settings.llm_model)
    return None
