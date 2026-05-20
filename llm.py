"""
llm.py — Gemini wrapper (google-genai SDK).

KEY FINDING: The SDK defaults to api_version='v1beta' which supports:
  - generate_content() with system_instruction  ✅
  - embed_content() with text-embedding-004     ✅

DO NOT override api_version — any override breaks one or both endpoints.
One default client handles everything.

Design constraints (free tier safe):
  - Exactly 1 generate() call per user query.
  - Exponential back-off on 429 / quota errors.
  - embed() uses a separate free quota (1 500 RPM).
"""

import json
import time
import google.genai as genai
from google.genai import types

import settings

# ── Single client — default api_version (v1beta) ──────────────
# DO NOT pass http_options or api_version here.
# v1beta supports both generate_content AND embed_content.
_client = genai.Client(api_key=settings.GEMINI_API_KEY)


# ── Generation ────────────────────────────────────────────────

def generate(prompt: str, system: str = "") -> str:
    """
    Send ONE prompt to Gemini and return the text response.
    Retries up to 3 times with exponential back-off on quota errors.

    This is the ONLY generate endpoint call in the entire agent.
    Called exactly once per user query.
    """
    cfg = types.GenerateContentConfig(
        temperature=settings.TEMPERATURE,
        max_output_tokens=settings.MAX_OUTPUT_TOKENS,
        system_instruction=system if system else None,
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
                wait = 2 ** (attempt + 1)   # 2s → 4s → 8s
                print(f"  [LLM] Rate limit — waiting {wait}s (attempt {attempt+1}/3)")
                time.sleep(wait)
            else:
                raise

    raise RuntimeError(
        "Gemini quota exceeded after 3 retries. Wait a minute and try again."
    )


def generate_json(prompt: str, system: str = "") -> dict | list:
    """
    Ask Gemini for a JSON response and parse it.
    Strips markdown fences if the model wraps output in them.
    Still counts as exactly 1 generate() call.
    """
    sys_json = (
        (system + "\n\n" if system else "")
        + "Return ONLY valid JSON — no markdown fences, no prose."
    )
    raw   = generate(prompt, system=sys_json)
    clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
    return json.loads(clean)


# ── Embedding ─────────────────────────────────────────────────

def embed(text: str) -> list[float]:
    """
    Embed text using Gemini text-embedding-004 (output dim=768).
    Works on default v1beta endpoint — no api_version override needed.
    Free quota: 1 500 RPM — does NOT count against generate quota.
    """
    resp = _client.models.embed_content(
        model="text-embedding-004",
        contents=text,
    )
    return resp.embeddings[0].values
