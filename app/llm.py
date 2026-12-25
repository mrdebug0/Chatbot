"""LLM provider abstraction supporting Google Gemini, OpenRouter, OpenAI, Groq, and OpenAI-compatible APIs."""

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


def _split_keys(raw_keys: str) -> list[str]:
    return [k.strip() for k in raw_keys.split(",") if k.strip()]


class GeminiLLMClient:
    """Async Gemini client backed by the official google-genai Interactions API."""

    def __init__(self, settings: Settings) -> None:
        raw = settings.gemini_api_key or settings.llm_api_key
        keys = _split_keys(raw)
        if not keys:
            raise LLMError("GEMINI_API_KEY (or LLM_API_KEY) is not configured.")
        self._clients = [genai.Client(api_key=k) for k in keys]
        self._key_idx = 0
        self._default_model = settings.llm_model or settings.gemini_model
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
        last_exc: Exception | None = None
        total_keys = len(self._clients)

        for offset in range(total_keys):
            idx = (self._key_idx + offset) % total_keys
            client = self._clients[idx]
            try:
                interaction = await client.aio.interactions.create(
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
                self._key_idx = idx
                raw_text = getattr(interaction, "output_text", None) or ""
                if not raw_text:
                    raise LLMError("Gemini API returned empty output_text.")
                return response_model.model_validate_json(_extract_json_text(raw_text))
            except LLMError:
                raise
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if total_keys > 1 and ("429" in msg or "quota" in msg or "rate" in msg or "resource_exhausted" in msg):
                    logger.warning("Gemini key slot %d rate-limited; rotating to next key.", idx)
                    continue
                raise LLMError(f"Gemini API request failed: {exc}") from exc

        raise LLMError(f"All Gemini API keys failed: {last_exc}")


class OpenAICompatibleLLMClient:
    """Async client for OpenRouter, OpenAI, Groq, or any OpenAI-compatible chat completions API."""

    def __init__(
        self,
        *,
        api_keys: list[str],
        model: str,
        base_url: str,
        timeout: float,
        fallback_models: list[str] | None = None,
    ) -> None:
        if not api_keys:
            raise LLMError("API key is not configured for OpenAI-compatible provider.")
        self._api_keys = api_keys
        self._key_idx = 0
        self._default_model = model
        self._fallback_models = [m for m in (fallback_models or []) if m and m != model]
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    async def generate_structured(
        self,
        *,
        system_instruction: str,
        prompt: str,
        response_model: type[T],
        model_override: str | None = None,
        thinking_level: str = "low",
    ) -> T:
        import asyncio

        del thinking_level
        primary = model_override or self._default_model
        candidate_models = [primary] + [m for m in self._fallback_models if m != primary]
        schema_json = json.dumps(response_model.model_json_schema(), separators=(",", ":"))
        sys_msg = (
            f"{system_instruction}\n\n"
            f"Respond ONLY with valid JSON matching this JSON Schema:\n{schema_json}"
        )

        last_exc: Exception | None = None
        total_keys = len(self._api_keys)
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            for model in candidate_models:
                payload = {
                    "model": model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": prompt},
                    ],
                }
                for offset in range(total_keys):
                    idx = (self._key_idx + offset) % total_keys
                    headers = {
                        "Authorization": f"Bearer {self._api_keys[idx]}",
                        "Content-Type": "application/json",
                    }
                    for retry in range(2):
                        try:
                            resp = await client.post(
                                f"{self._base_url}/chat/completions",
                                headers=headers,
                                json=payload,
                            )
                            if resp.status_code == 429:
                                last_exc = httpx.HTTPStatusError("429", request=resp.request, response=resp)
                                retry_after = resp.headers.get("retry-after")
                                wait_s = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else 1.5
                                if offset < total_keys - 1:
                                    logger.warning("Rate limited (429) on key %d; rotating.", idx)
                                    break
                                if model != candidate_models[-1]:
                                    logger.warning("Rate limited (429) on model %s; trying fallback.", model)
                                    break
                                if retry == 0 and wait_s <= 6.0:
                                    await asyncio.sleep(wait_s)
                                    continue
                                break
                            if resp.status_code in (400, 413) and model != candidate_models[-1]:
                                logger.warning(
                                    "HTTP %d on model %s (%s); trying fallback.",
                                    resp.status_code,
                                    model,
                                    resp.text[:160],
                                )
                                last_exc = httpx.HTTPStatusError(str(resp.status_code), request=resp.request, response=resp)
                                break
                            resp.raise_for_status()
                            data = resp.json()
                            self._key_idx = idx
                            raw_text = data["choices"][0]["message"]["content"]
                            return response_model.model_validate_json(_extract_json_text(raw_text))
                        except Exception as exc:
                            last_exc = exc
                            if offset < total_keys - 1 and "429" in str(exc):
                                break
                            raise LLMError(f"LLM API request failed: {exc}") from exc

        raise LLMError(f"All LLM attempts failed: {last_exc}")


def build_llm_client(settings: Settings) -> LLMClient:
    """Create the configured LLM client."""
    provider = settings.llm_provider
    if provider == "gemini":
        return GeminiLLMClient(settings)

    if provider == "openrouter":
        keys = _split_keys(settings.openrouter_api_key or settings.llm_api_key)
        model = settings.llm_model or settings.openrouter_model
        base_url = settings.llm_base_url or settings.openrouter_base_url
        return OpenAICompatibleLLMClient(
            api_keys=keys,
            model=model,
            base_url=base_url,
            timeout=settings.llm_timeout_seconds,
        )

    if provider == "openai":
        keys = _split_keys(settings.llm_api_key)
        return OpenAICompatibleLLMClient(
            api_keys=keys,
            model=settings.llm_model or "gpt-4o-mini",
            base_url=settings.llm_base_url or "https://api.openai.com/v1",
            timeout=settings.llm_timeout_seconds,
        )

    if provider == "groq":
        keys = _split_keys(settings.llm_api_key)
        fallbacks = _split_keys(settings.llm_fallback_models) or [
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-20b",
        ]
        return OpenAICompatibleLLMClient(
            api_keys=keys,
            model=settings.llm_model or "openai/gpt-oss-120b",
            base_url=settings.llm_base_url or "https://api.groq.com/openai/v1",
            timeout=settings.llm_timeout_seconds,
            fallback_models=fallbacks,
        )

    # openai_compatible
    keys = _split_keys(settings.llm_api_key)
    if not settings.llm_base_url or not settings.llm_model:
        raise LLMError("LLM_BASE_URL and LLM_MODEL are required for llm_provider='openai_compatible'.")
    return OpenAICompatibleLLMClient(
        api_keys=keys,
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        timeout=settings.llm_timeout_seconds,
    )
