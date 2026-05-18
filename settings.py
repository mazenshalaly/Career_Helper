"""
settings.py — single source of truth for all configuration.

Reads from .env via python-dotenv.
Every other module imports from here — no os.getenv() elsewhere.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")


def _need(key: str) -> str:
    val = os.getenv(key, "").strip()
    if not val or val.startswith("your_") or val.startswith("tvly-your"):
        raise EnvironmentError(
            f"\n\n  ❌  {key} is not set in your .env file.\n"
            f"     1.  cp .env.example .env\n"
            f"     2.  Open .env and paste your real {key}\n"
        )
    return val


def _opt(key: str, default: str = "") -> str:
    v = os.getenv(key, "").strip()
    return v if v and not v.startswith("your_") else default


# ── Required ──────────────────────────────────────────────────
GEMINI_API_KEY:   str = _need("GEMINI_API_KEY")
PINECONE_API_KEY: str = _need("PINECONE_API_KEY")
PINECONE_INDEX:   str = _need("PINECONE_INDEX")
TAVILY_API_KEY:   str = _need("TAVILY_API_KEY")

# ── Model (free-tier safe default) ────────────────────────────
# gemini-2.5-flash-lite → 15 RPM / 1 000 RPD on free tier
GEMINI_MODEL: str = _opt("GEMINI_MODEL", "gemini-2.5-flash-lite")

# ── Limits — keeps us inside Gemini free tier ─────────────────
#   The whole agent makes exactly 1 LLM call per user query.
#   These token limits ensure short, fast responses.
MAX_OUTPUT_TOKENS: int = 900    # enough for a good answer, not wasteful
TEMPERATURE:       float = 0.2  # low = consistent JSON / structured output

# ── Tavily ────────────────────────────────────────────────────
TAVILY_MAX_RESULTS: int = 4     # 4 results = enough context, saves quota

# ── Pinecone ──────────────────────────────────────────────────
PINECONE_TOP_K:  int = 3        # retrieve 3 nearest chunks per query
EMBED_DIM:       int = 768      # gemini text-embedding-004 output dimension

# ── SQLite ────────────────────────────────────────────────────
DB_PATH: str = _opt("DB_PATH", "data/memory.db")
