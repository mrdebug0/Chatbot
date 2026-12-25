"""LLM provider abstraction supporting Google Gemini (Interactions API) and OpenRouter."""

from __future__ import annotations

import json
import logging
import re
from typing import Protocol, TypeVar

import httpx
from google import genai
from pydantic import BaseModel

from app.config import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class LLMError(Exception):
    """Raised when an LLM call fails or returns invalid structured output."""


class LLMClient(Protocol):
    """Protocol for structured JSON generation."""

    async def generate_structured(
        self,
        *,
        system_instruction: str,
        prompt: str,
        response_model: type[T],
        model_override: str | None = None,
        thinking_level: str = "low",
    ) -> T:
        """Generate a response conforming to `response_model`."""


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    match = _JSON_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class GeminiLLMClient:
    """Async Gemini client backed by the official google-genai Interactions API."""

    def __init__(self, settings: Settings) -> None:
        if not settings.gemini_api_key:
            raise LLMError("GEMINI_API_KEY is not configured.")
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._default_model = settings.gemini_model
        self._timeout = settings.llm_timeout_seconds

    async def generate_structured(
        self,
        *,
        system_instruction: str,
        prompt: str,
        response_model: type[T],
        model_override: str | None = None,
        thinking_level: str = "low",
    ) -> T:
        model = model_override or self._default_model
        try:
            interaction = await self._client.aio.interactions.create(
                model=model,
                input=prompt,
                system_instruction=system_instruction,
                store=False,
                generation_config={"thinking_level": thinking_level},
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": response_model.model_json_schema(),
                },
                timeout=self._timeout,
            )
        except Exception as exc:
            raise LLMError(f"Gemini API request failed: {exc}") from exc

        raw_text = getattr(interaction, "output_text", None) or ""
        if not raw_text:
            raise LLMError("Gemini API returned empty output_text.")

        try:
            return response_model.model_validate_json(_extract_json_text(raw_text))
        except Exception as exc:
            raise LLMError(f"Failed to parse Gemini JSON output: {exc}") from exc


class OpenRouterLLMClient:
    """Async OpenRouter client using OpenAI-compatible chat completions."""

    def __init__(self, settings: Settings) -> None:
        if not settings.openrouter_api_key:
            raise LLMError("OPENROUTER_API_KEY is not configured.")
        self._api_key = settings.openrouter_api_key
        self._default_model = settings.openrouter_model
        self._base_url = settings.openrouter_base_url.rstrip("/")
        self._timeout = settings.llm_timeout_seconds

    async def generate_structured(
        self,
        *,
        system_instruction: str,
        prompt: str,
        response_model: type[T],
        model_override: str | None = None,
        thinking_level: str = "low",
    ) -> T:
        del thinking_level  # OpenRouter generic chat endpoint does not use Gemini thinking_level
        model = model_override or self._default_model
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        sys_msg = (
            f"{system_instruction}\n\n"
            f"Respond ONLY with valid JSON matching this JSON Schema:\n{schema_json}"
        )
        payload = {
            "model": model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(
                    f"{self._base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            raise LLMError(f"OpenRouter request failed: {exc}") from exc

        try:
            raw_text = data["choices"][0]["message"]["content"]
            return response_model.model_validate_json(_extract_json_text(raw_text))
        except Exception as exc:
            raise LLMError(f"Failed to parse OpenRouter JSON output: {exc}") from exc


def build_llm_client(settings: Settings) -> LLMClient:
    """Create the configured LLM client."""
    if settings.llm_provider == "openrouter":
        return OpenRouterLLMClient(settings)
    return GeminiLLMClient(settings)
