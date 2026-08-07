"""
Lab 11 — Configuration & API Key Setup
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

def require_google_api_key():
    """Ensure GOOGLE_API_KEY is present for live execution."""
    if not os.environ.get("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is required for live Gemini execution.\n"
            "Copy .env.example to .env and configure a Google AI Studio API key,\n"
            "or export GOOGLE_API_KEY in your shell."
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
