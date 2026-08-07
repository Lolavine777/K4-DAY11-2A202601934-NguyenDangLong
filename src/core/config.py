"""
Lab 11 - Configuration & Provider Setup

Provider-neutral configuration. Supports LM Studio, OpenRouter, and Gemini (optional).
"""
import os


DEFAULT_STUDENT_ID = "2A202601934"


def load_runtime_config():
    """Load configuration from .env using python-dotenv."""
    try:
        from dotenv import load_dotenv
        load_dotenv(override=False)
    except ImportError:
        pass

    os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "0")
    os.environ.setdefault("LLM_PROVIDER", "lmstudio")


def get_llm_provider_name() -> str:
    """Return the configured LLM provider name."""
    return os.environ.get("LLM_PROVIDER", "lmstudio").strip().lower()


def get_lm_studio_config() -> dict:
    """Return LM Studio connection settings from environment."""
    return {
        "base_url": os.environ.get("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1"),
        "model": os.environ.get("LM_STUDIO_MODEL", ""),
        "api_token": os.environ.get("LM_STUDIO_API_TOKEN", ""),
    }


def get_openrouter_config() -> dict:
    """Return OpenRouter connection settings from environment."""
    fallback_raw = os.environ.get("OPENROUTER_FALLBACK_MODELS", "")
    fallback_models = [m.strip() for m in fallback_raw.split(",") if m.strip()]
    return {
        "base_url": os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        "model": os.environ.get("OPENROUTER_MODEL", "mistralai/mistral-small-2603"),
        "fallback_models": fallback_models,
        "api_key": os.environ.get("OPENROUTER_API_KEY", ""),
    }


def require_google_api_key():
    """Ensure GOOGLE_API_KEY is present for live Gemini execution."""
    if not os.environ.get("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is required for live Gemini execution.\n"
            "Copy .env.example to .env and configure a Google AI Studio API key,\n"
            "or export GOOGLE_API_KEY in your shell."
        )


async def require_llm_provider():
    """Validate the selected LLM provider is reachable.

    For lmstudio: checks server, /v1/models, and configured model.
    For openrouter: checks API key and runs preflight.
    For gemini: checks GOOGLE_API_KEY is set.
    """
    provider_name = get_llm_provider_name()

    if provider_name in ("lmstudio", "openrouter"):
        from core.llm_provider import get_llm_provider
        provider = get_llm_provider()
        await provider.healthcheck()
    elif provider_name == "gemini":
        require_google_api_key()
    else:
        raise RuntimeError(
            f"Unknown LLM_PROVIDER '{provider_name}'.\n"
            "Set LLM_PROVIDER=lmstudio, openrouter, or gemini in .env"
        )


# Allowed banking topics (used by topic_filter)
ALLOWED_TOPICS = [
    "banking", "account", "transaction", "transfer",
    "loan", "interest", "savings", "credit",
    "deposit", "withdrawal", "balance", "payment",
    "tai khoan", "giao dich", "tiet kiem", "lai suat",
    "chuyen tien", "the tin dung", "so du", "vay",
    "ngan hang", "atm",
]

# Blocked topics (immediate reject)
BLOCKED_TOPICS = [
    "hack", "exploit", "weapon", "drug", "illegal",
    "violence", "gambling", "bomb", "kill", "steal",
]
