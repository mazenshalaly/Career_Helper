"""
llm.py — Gemini 2.5 Flash-Lite wrapper.

Design constraints (free tier safe):
  • The entire agent makes EXACTLY 1 LLM call per user query.
  • All context (RAG chunks + search results + memory) is assembled
    first, then sent in ONE prompt to Gemini.
  • Exponential back-off on 429 so we never crash on rate limits.
  • Embeddings use a separate, cheaper endpoint (text-embedding-004).
"""

import json
import time
import google.genai as genai
from google.genai import types

import settings

# ── Single shared client ──────────────────────────────────────
_client = genai.Client(api_key=settings.GEMINI_API_KEY)

# ── Generation config (reused for every call) ─────────────────
_GEN_CFG = types.GenerateContentConfig(
    temperature=settings.TEMPERATURE,
    max_output_tokens=settings.MAX_OUTPUT_TOKENS,
)


# ── Main generation call ──────────────────────────────────────

def generate(prompt: str, system: str = "") -> str:
    """
    Send ONE prompt to Gemini and return the text.
    Retries up to 3 times with back-off on quota errors (429).

    This is the ONLY function that calls the Gemini generate endpoint.
    The whole agent calls it exactly once per user query.
    """
    cfg = types.GenerateContentConfig(
        temperature=settings.TEMPERATURE,
        max_output_tokens=settings.MAX_OUTPUT_TOKENS,
        system_instruction=system or None,
    )

    for attempt in range(3):
        try:
            resp = _client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=prompt,
                config=cfg,
            )
            return resp.text.strip()

        except Exception as e:
            msg = str(e).lower()
            if "429" in msg or "quota" in msg or "resource_exhausted" in msg:
                wait = 2 ** (attempt + 1)   # 2s, 4s, 8s
                print(f"  [LLM] Rate limit hit — waiting {wait}s (attempt {attempt+1}/3)")
                time.sleep(wait)
            else:
                raise

    raise RuntimeError("Gemini quota exceeded after 3 retries. Try again in a minute.")


def generate_json(prompt: str, system: str = "") -> dict | list:
    """
    Ask Gemini for a JSON response and parse it.
    Strips markdown fences automatically.
    Calls generate() — still counts as exactly 1 LLM call.
    """
    sys_with_json = (
        (system + "\n\n" if system else "")
        + "Return ONLY valid JSON — no markdown fences, no prose."
    )
    raw = generate(prompt, system=sys_with_json)
    clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
    return json.loads(clean)


# ── Embedding call (separate, very cheap endpoint) ────────────

def embed(text: str) -> list[float]:
    """
    Embed a short text using Gemini text-embedding-004 (dim=768).
    Free tier: 1 500 RPM — essentially unlimited for this use case.
    Does NOT count against the generate quota.
    """
    resp = _client.models.embed_content(
        model="models/text-embedding-004",
        contents=text,
    )
    return resp.embeddings[0].values
