"""
search.py — Tavily web search tool.

Free tier: 1 000 searches / month (≈ 33/day).
We call Tavily only when the orchestrator decides it's needed
(e.g., user asks about jobs or specific industry info).
Results are fed directly into the single Gemini prompt — no extra LLM call.
"""

from tavily import TavilyClient
import settings

_client = TavilyClient(api_key=settings.TAVILY_API_KEY)


def web_search(query: str, max_results: int = None) -> list[dict]:
    """
    Search the web and return clean result snippets.

    Returns list of dicts with keys: title, url, content (snippet).
    max_results defaults to settings.TAVILY_MAX_RESULTS (4).
    """
    n = max_results or settings.TAVILY_MAX_RESULTS
    try:
        resp = _client.search(
            query=query,
            search_depth="basic",   # "basic" uses fewer Tavily credits than "advanced"
            max_results=n,
            include_answer=False,   # we let Gemini do the synthesis
        )
        results = []
        for r in resp.get("results", []):
            results.append({
                "title":   r.get("title", ""),
                "url":     r.get("url", ""),
                "content": r.get("content", "")[:400],  # keep snippets short
            })
        return results
    except Exception as e:
        print(f"  [Search] Tavily error: {e}")
        return []


def format_for_prompt(results: list[dict]) -> str:
    """Format search results as a compact string ready to embed in an LLM prompt."""
    if not results:
        return "No web results found."
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r['title']}\n    {r['content']}\n    Source: {r['url']}")
    return "\n\n".join(lines)
