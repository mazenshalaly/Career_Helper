"""
llm.py — Gemini wrapper (google-genai SDK).
"""

import json
import time
import google.genai as genai
from google.genai import types

import settings

_client = genai.Client(api_key=settings.GEMINI_API_KEY)


def generate(prompt: str, system: str = "") -> str:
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
                wait = 2 ** (attempt + 1)
                print(f"  [LLM] Rate limit — waiting {wait}s (attempt {attempt+1}/3)")
                time.sleep(wait)
            else:
                raise

    raise RuntimeError("Gemini quota exceeded after 3 retries.")


def generate_json(prompt: str, system: str = "") -> dict | list:
    sys_json = (
        (system + "\n\n" if system else "")
        + "Return ONLY valid JSON — no markdown fences, no prose."
    )
    raw = generate(prompt, system=sys_json)
    clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
    return json.loads(clean)


def embed(text: str) -> list[float]:
    """
    Embed text using Gemini embedding model.
    """
    resp = _client.models.embed_content(
        model="models/gemini-embedding-001",
        contents=text,
    )
    return resp.embeddings[0].values