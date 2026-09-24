from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CHATS_DIR = ROOT / "chats"
DATA_DIR = ROOT / "data"
INDEX_DIR = DATA_DIR / "index"

load_dotenv(ROOT / ".env", override=True)

INDEX_VERSION = 6
SESSION_GAP_HOURS = 4
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
XAI_BASE_URL = "https://api.x.ai/v1"
DEFAULT_OPENROUTER_MODEL = "google/gemini-2.5-flash-lite"
DEFAULT_XAI_MODEL = "grok-4.7"

# Conversation windows stored in the BM25 index.
WINDOW_SIZE = 12
WINDOW_STRIDE = 6
CONTEXT_SIZE = 8
RETRIEVE_K = 6
# Last messages sent to the model. A longer window feeds "Hmm"/"Ok" loops back in.
LIVE_HISTORY = 6
# Same sender within this gap is one reply block, so short lines can join a real sentence.
BURST_GAP_SECONDS = 180
# Reply blocks shorter than this, or made only of filler, are not retrieved.
MIN_CHUNK_CHARS = 15
GEN_TEMPERATURE = 0.7
GEN_TOP_P = 0.9
GEN_FREQUENCY_PENALTY = 0.7
GEN_PRESENCE_PENALTY = 0.5
GEN_MAX_TOKENS = 150


def api_key() -> str:
    for name in ("OPENROUTER_API_KEY", "XAI_API_KEY", "OPENAI_API_KEY"):
        value = (os.getenv(name) or "").strip()
        if value:
            return value
    return ""


def uses_openrouter(key: str | None = None) -> bool:
    key = api_key() if key is None else key
    provider = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    if provider == "openrouter":
        return True
    if provider == "xai":
        return False
    base = (os.getenv("OPENAI_BASE_URL") or "").rstrip("/")
    if "openrouter.ai" in base:
        return True
    return key.startswith("sk-or-")


def api_base_url() -> str:
    override = (os.getenv("OPENAI_BASE_URL") or "").strip()
    if override:
        return override.rstrip("/")
    return OPENROUTER_BASE_URL if uses_openrouter() else XAI_BASE_URL


def chat_model() -> str:
    for name in ("OPENROUTER_MODEL", "XAI_MODEL", "OPENAI_MODEL"):
        value = (os.getenv(name) or "").strip()
        if value:
            return value
    return DEFAULT_OPENROUTER_MODEL if uses_openrouter() else DEFAULT_XAI_MODEL


def xai_api_key() -> str:
    return api_key()


def xai_model() -> str:
    return chat_model()


def configured_you() -> str | None:
    value = (os.getenv("LIFE_CHAT_YOU") or "").strip()
    return value or None
