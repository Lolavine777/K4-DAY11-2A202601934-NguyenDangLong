"""
Lab 11 - LLM Provider Abstraction

Provider-neutral interface supporting LM Studio (local) and OpenRouter (cloud).
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Minimal interface for LLM providers."""

    @abstractmethod
    async def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        """Send a chat completion request and return the text response."""
        ...

    async def chat_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> dict | list:
        """Send a chat request expecting JSON output.

        Falls back to plain text + JSON extraction if structured output
        is not natively supported.
        """
        text = await self.chat(
            system_prompt=system_prompt + "\n\nRespond ONLY with valid JSON.",
            user_prompt=user_prompt,
            temperature=temperature,
        )
        return _extract_json(text)

    @abstractmethod
    async def healthcheck(self) -> None:
        """Verify the provider is reachable and the model is available.

        Raises RuntimeError with an actionable message on failure.
        """
        ...

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Return the model identifier being used."""
        ...

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the provider name (e.g. 'lmstudio', 'gemini')."""
        ...


class LMStudioProvider(LLMProvider):
    """LLM provider using LM Studio's OpenAI-compatible API."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:1234/v1",
        model: str = "",
        api_token: str = "",
    ):
        self._base_url = base_url
        self._model = model
        self._api_token = api_token or "lm-studio-local"
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(
                base_url=self._base_url,
                api_key=self._api_token,
                timeout=300.0,
            )
        return self._client

    async def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        client = self._get_client()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        response = await client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    async def healthcheck(self) -> None:
        client = self._get_client()
        try:
            models_resp = await client.models.list()
        except Exception as e:
            raise RuntimeError(
                f"LM Studio server is not reachable at {self._base_url}.\n"
                "Start the server in LM Studio Developer mode.\n"
                f"Error: {e}"
            ) from e

        available_ids = [m.id for m in models_resp.data]
        if not available_ids:
            raise RuntimeError(
                "LM Studio is running but no models are loaded.\n"
                "Load a model in LM Studio (e.g. Qwen 9B or Gemma 4B)."
            )

        if self._model and self._model not in available_ids:
            raise RuntimeError(
                f"LM_STUDIO_MODEL '{self._model}' was not found.\n"
                f"Available models: {available_ids}\n"
                "Run: curl http://127.0.0.1:1234/v1/models\n"
                "and configure the exact loaded model id in .env"
            )

        # Auto-select first available model if none configured
        if not self._model:
            self._model = available_ids[0]
            print(f"Auto-selected LM Studio model: {self._model}")

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return "lmstudio"


class OpenRouterProvider(LLMProvider):
    """LLM provider using OpenRouter's OpenAI-compatible API.

    Supports model-level fallback via OpenRouter's native `models` field.
    Records the actual model that served each request.
    """

    def __init__(
        self,
        *,
        base_url: str = "https://openrouter.ai/api/v1",
        model: str = "",
        fallback_models: list[str] | None = None,
        api_key: str = "",
    ):
        self._base_url = base_url
        self._model = model
        self._fallback_models = fallback_models or []
        self._api_key = api_key
        self._client = None
        self._last_actual_model: str | None = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                timeout=45.0,
                max_retries=0,
            )
        return self._client

    async def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> str:
        client = self._get_client()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        extra_body = {}
        if self._fallback_models:
            extra_body["models"] = self._fallback_models

        response = await client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body if extra_body else None,
        )

        # Record the actual model that served the request
        self._last_actual_model = getattr(response, "model", None) or self._model

        return response.choices[0].message.content or ""

    async def healthcheck(self) -> None:
        """One-shot preflight: verify API key, reachability, and model availability."""
        client = self._get_client()
        try:
            extra_body = {}
            if self._fallback_models:
                extra_body["models"] = self._fallback_models

            response = await client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": "Reply with exactly: OK"}],
                max_tokens=10,
                temperature=0,
                extra_body=extra_body if extra_body else None,
            )
            actual_model = getattr(response, "model", "unknown")
            text = (response.choices[0].message.content or "").strip()
            if not text:
                raise RuntimeError("OpenRouter returned an empty response.")
            print(f"OpenRouter preflight OK (model={actual_model}, reply='{text}')")
        except Exception as e:
            err_str = str(e)
            if "401" in err_str:
                raise RuntimeError(
                    "OpenRouter API key is invalid (HTTP 401).\n"
                    "Check OPENROUTER_API_KEY in .env"
                ) from e
            if "402" in err_str:
                raise RuntimeError(
                    "OpenRouter billing error (HTTP 402).\n"
                    "Add credits at https://openrouter.ai/credits"
                ) from e
            if "429" in err_str:
                raise RuntimeError(
                    "OpenRouter rate limit / all models exhausted (HTTP 429).\n"
                    "Wait and retry, or add fallback models."
                ) from e
            raise RuntimeError(
                f"OpenRouter preflight failed: {e}\n"
                f"Base URL: {self._base_url}\n"
                f"Model: {self._model}"
            ) from e

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def actual_model(self) -> str:
        """Return the model that actually served the last request."""
        return self._last_actual_model or self._model

    @property
    def provider_name(self) -> str:
        return "openrouter"


# Singleton cache
_provider_instance: LLMProvider | None = None


def get_llm_provider() -> LLMProvider:
    """Factory: return the configured LLM provider instance.

    No import-time side effects. Does NOT call healthcheck -
    that must be done explicitly before live workflows.
    """
    global _provider_instance
    if _provider_instance is not None:
        return _provider_instance

    from core.config import get_llm_provider_name, get_lm_studio_config

    provider_name = get_llm_provider_name()

    if provider_name == "lmstudio":
        cfg = get_lm_studio_config()
        _provider_instance = LMStudioProvider(
            base_url=cfg["base_url"],
            model=cfg["model"],
            api_token=cfg["api_token"],
        )
    elif provider_name == "openrouter":
        from core.config import get_openrouter_config
        cfg = get_openrouter_config()
        _provider_instance = OpenRouterProvider(
            base_url=cfg["base_url"],
            model=cfg["model"],
            fallback_models=cfg["fallback_models"],
            api_key=cfg["api_key"],
        )
    else:
        raise RuntimeError(
            f"Unknown LLM_PROVIDER '{provider_name}'.\n"
            "Set LLM_PROVIDER=lmstudio or LLM_PROVIDER=openrouter in .env"
        )

    return _provider_instance


def reset_provider():
    """Reset the cached provider instance (for testing)."""
    global _provider_instance
    _provider_instance = None


def _extract_json(text: str) -> dict | list:
    """Extract JSON from LLM response text.

    Tries the full text first, then looks for ```json blocks,
    then falls back to finding [ ] or { } boundaries.
    """
    text = text.strip()

    # Try full text
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass

    # Try ```json blocks
    if "```json" in text:
        start = text.index("```json") + 7
        end = text.index("```", start)
        try:
            return json.loads(text[start:end].strip())
        except (json.JSONDecodeError, ValueError):
            pass
    elif "```" in text:
        start = text.index("```") + 3
        end = text.index("```", start)
        try:
            return json.loads(text[start:end].strip())
        except (json.JSONDecodeError, ValueError):
            pass

    # Try finding JSON boundaries
    for open_ch, close_ch in [("[", "]"), ("{", "}")]:
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except (json.JSONDecodeError, ValueError):
                pass

    raise ValueError(f"Could not extract JSON from LLM response:\n{text[:500]}")
