from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CHATS_DIR = ROOT / "chats"
DATA_DIR = ROOT / "data"
INDEX_DIR = DATA_DIR / "index"

load_dotenv(ROOT / ".env")

INDEX_VERSION = 4
XAI_BASE_URL = "https://api.x.ai/v1"
DEFAULT_MODEL = "grok-4.7"

WINDOW_SIZE = 12
WINDOW_STRIDE = 6
CONTEXT_SIZE = 8
RETRIEVE_K = 8
LIVE_HISTORY = 24


def xai_api_key() -> str:
    return (os.getenv("XAI_API_KEY") or "").strip()


def xai_model() -> str:
    return (os.getenv("XAI_MODEL") or DEFAULT_MODEL).strip()


def configured_you() -> str | None:
    value = (os.getenv("LIFE_CHAT_YOU") or "").strip()
    return value or None
