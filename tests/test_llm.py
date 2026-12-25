"""Tests for LLM provider selection and key rotation."""

import pytest

from app.config import Settings
from app.llm import GeminiLLMClient, LLMError, OpenAICompatibleLLMClient, build_llm_client


def test_build_llm_client_supports_openai_and_groq():
    openai_client = build_llm_client(
        Settings(_env_file=None, llm_provider="openai", llm_api_key="sk-1,sk-2")
    )
    assert isinstance(openai_client, OpenAICompatibleLLMClient)
    assert openai_client._default_model == "gpt-4o-mini"
    assert openai_client._api_keys == ["sk-1", "sk-2"]

    groq_client = build_llm_client(
        Settings(_env_file=None, llm_provider="groq", llm_api_key="gsk-1")
    )
    assert isinstance(groq_client, OpenAICompatibleLLMClient)
    assert groq_client._default_model == "openai/gpt-oss-120b"


def test_build_llm_client_gemini_supports_multiple_keys():
    client = build_llm_client(
        Settings(_env_file=None, llm_provider="gemini", gemini_api_key="k1, k2")
    )
    assert isinstance(client, GeminiLLMClient)
    assert len(client._clients) == 2


def test_openai_compatible_requires_base_url_and_model():
    with pytest.raises(LLMError):
        build_llm_client(
            Settings(_env_file=None, llm_provider="openai_compatible", llm_api_key="k1")
        )
