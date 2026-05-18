"""
graph.py — Career Compass Mini LangGraph agent.

4 nodes, exactly 1 Gemini generate() call per user query:

  ┌─────────────────────────────────────────────────────────┐
  │  START                                                  │
  │    ↓                                                    │
  │  [1] orchestrator                                       │
  │      Gemini-free: NO LLM call here.                    │
  │      Rule-based routing: reads query keywords + state. │
  │      Decides: needs_rag?, needs_search?, search_query  │
  │    ↓                                                    │
  │  [2] rag_retriever  (conditional — skipped if no CV)   │
  │      Embeds query → Pinecone → top-K chunks            │
  │      No LLM call.                                      │
  │    ↓                                                    │
  │  [3] web_searcher   (conditional — skipped if not job) │
  │      Tavily search → clean snippets                    │
  │      No LLM call.                                      │
  │    ↓                                                    │
  │  [4] responder                                         │
  │      Assembles ALL context into ONE prompt → Gemini    │
  │      ← THE ONLY LLM CALL IN THE ENTIRE PIPELINE →     │
  │      Saves answer to SQLite.                           │
  │    ↓                                                    │
  │  END                                                    │
  └─────────────────────────────────────────────────────────┘

Total Gemini generate() calls per user query: 1
Total Gemini embed() calls: 1 (for RAG retrieval, free endpoint)
Total Tavily calls: 0 or 1 depending on query type
"""

import re
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END

import settings
from llm import generate
from memory import load_profile, log_session
from rag import retrieve, has_resume
from search import web_search, format_for_prompt


# ── State ─────────────────────────────────────────────────────

class State(TypedDict):
    # Input
    user_id:      str
    query:        str

    # Routing flags (set by orchestrator — no LLM)
    needs_rag:    bool
    needs_search: bool
    search_query: str          # refined query for Tavily

    # Retrieved context
    rag_chunks:   list[str]    # from Pinecone
    search_hits:  list[dict]   # from Tavily

    # User profile from SQLite
    profile:      dict

    # Output
    answer:       str


# ── Node 1 — Orchestrator (ZERO LLM calls) ───────────────────

# Keywords that trigger Tavily search
_JOB_KEYWORDS = {
    "job", "jobs", "hiring", "vacancy", "role", "position",
    "salary", "remote", "internship", "career", "work",
    "opportunity", "employment", "recruit",
}
_COURSE_KEYWORDS = {
    "course", "learn", "study", "skill", "tutorial",
    "training", "certification", "bootcamp", "udemy", "coursera",
}
_SEARCH_KEYWORDS = _JOB_KEYWORDS | _COURSE_KEYWORDS | {
    "news", "trend", "latest", "2024", "2025",
}


def orchestrator(state: State) -> State:
    """
    Rule-based router — decides what context to gather.
    Zero LLM calls. Keeps us inside free quota.

    Logic:
      needs_rag    = True if user has a resume in Pinecone
      needs_search = True if query contains job/course/live-info keywords
      search_query = cleaned, focused query for Tavily
    """
    print("\n[Node 1/4] orchestrator  (no LLM)")

    query      = state["query"].lower()
    words      = set(re.findall(r"\w+", query))
    user_id    = state["user_id"]

    needs_rag    = has_resume(user_id)
    needs_search = bool(words & _SEARCH_KEYWORDS)

    # Build a focused Tavily query (strip filler words)
    filler = {"i", "me", "my", "can", "you", "please", "find", "what",
              "is", "are", "the", "a", "an", "and", "for", "to", "of"}
    core_words = [w for w in state["query"].split() if w.lower() not in filler]
    search_query = " ".join(core_words[:8])  # keep it short for Tavily

    state["needs_rag"]    = needs_rag
    state["needs_search"] = needs_search
    state["search_query"] = search_query
    state["profile"]      = load_profile(user_id)

    print(f"  needs_rag={needs_rag}, needs_search={needs_search}")
    print(f"  search_query='{search_query}'")
    return state


# ── Node 2 — RAG Retriever (embedding call, NOT generate) ────

def rag_retriever(state: State) -> State:
    """
    Retrieve top-K resume chunks from Pinecone.
    Uses embed() — free quota, not the generate quota.
    """
    print("\n[Node 2/4] rag_retriever")

    if not state["needs_rag"]:
        print("  Skipped — no resume in Pinecone for this user.")
        state["rag_chunks"] = []
        return state

    chunks = retrieve(state["query"], state["user_id"])
    state["rag_chunks"] = chunks
    print(f"  Retrieved {len(chunks)} chunk(s) from Pinecone")
    return state


# ── Node 3 — Web Searcher (Tavily, no LLM) ───────────────────

def web_searcher(state: State) -> State:
    """
    Call Tavily for live results.
    Only fires when orchestrator set needs_search=True.
    """
    print("\n[Node 3/4] web_searcher")

    if not state["needs_search"]:
        print("  Skipped — query doesn't need live search.")
        state["search_hits"] = []
        return state

    hits = web_search(state["search_query"])
    state["search_hits"] = hits
    print(f"  Got {len(hits)} Tavily result(s)")
    return state


# ── Node 4 — Responder (THE ONLY LLM CALL) ───────────────────

_SYSTEM = (
    "You are Career Compass, a concise and helpful career advisor. "
    "Give specific, actionable advice. Use bullet points. "
    "Stay under 350 words. Never fabricate job listings or URLs."
)


def responder(state: State) -> State:
    """
    Assemble all context into one prompt → ONE Gemini call → answer.
    Then persist to SQLite.
    """
    print("\n[Node 4/4] responder  ← single Gemini call")

    profile = state.get("profile", {})
    chunks  = state.get("rag_chunks", [])
    hits    = state.get("search_hits", [])

    # ── Build profile section ──────────────────────────────────
    if profile:
        skills   = ", ".join(profile.get("skills", [])[:12]) or "not specified"
        prof_txt = (
            f"User profile:\n"
            f"  Name: {profile.get('name','Unknown')}\n"
            f"  Skills: {skills}\n"
            f"  Experience: {profile.get('exp_years', 0)} years\n"
            f"  Education: {profile.get('education', 'N/A')}\n"
            f"  Target roles: {', '.join(profile.get('roles', []))}\n"
            f"  Location: {profile.get('location', 'not specified')}"
        )
    else:
        prof_txt = "User profile: not yet provided."

    # ── Build RAG section ──────────────────────────────────────
    if chunks:
        rag_txt = "Relevant resume context:\n" + "\n---\n".join(chunks)
    else:
        rag_txt = ""

    # ── Build search section ───────────────────────────────────
    if hits:
        search_txt = "Live web results:\n" + format_for_prompt(hits)
    else:
        search_txt = ""

    # ── Assemble final prompt ──────────────────────────────────
    sections = [prof_txt]
    if rag_txt:
        sections.append(rag_txt)
    if search_txt:
        sections.append(search_txt)
    sections.append(f"User question: {state['query']}")

    prompt = "\n\n".join(s for s in sections if s)

    # ── Single Gemini call ─────────────────────────────────────
    answer = generate(prompt, system=_SYSTEM)
    state["answer"] = answer

    # ── Persist to SQLite ──────────────────────────────────────
    log_session(
        user_id     = state["user_id"],
        query       = state["query"],
        answer      = answer,
        rag_chunks  = len(chunks),
        search_used = bool(hits),
    )

    print(f"  Answer: {len(answer)} chars | "
          f"RAG={len(chunks)} chunks | Search={bool(hits)}")
    return state


# ── Build graph ───────────────────────────────────────────────

def _build() -> StateGraph:
    g = StateGraph(State)

    g.add_node("orchestrator",  orchestrator)
    g.add_node("rag_retriever", rag_retriever)
    g.add_node("web_searcher",  web_searcher)
    g.add_node("responder",     responder)

    g.set_entry_point("orchestrator")
    # Linear — all nodes always run (orchestrator sets skip flags internally)
    g.add_edge("orchestrator",  "rag_retriever")
    g.add_edge("rag_retriever", "web_searcher")
    g.add_edge("web_searcher",  "responder")
    g.add_edge("responder",     END)

    return g.compile()


graph = _build()


# ── Public API ────────────────────────────────────────────────

def run(user_id: str, query: str) -> str:
    """
    Run the full pipeline for one user query.
    Returns the final answer string.
    Gemini generate() is called exactly ONCE inside.
    """
    initial: State = {
        "user_id":      user_id,
        "query":        query,
        "needs_rag":    False,
        "needs_search": False,
        "search_query": query,
        "rag_chunks":   [],
        "search_hits":  [],
        "profile":      {},
        "answer":       "",
    }

    print(f"\n{'═'*55}")
    print(f"  🧭 Career Compass Mini | user={user_id!r}")
    print(f"  Query: {query!r}")
    print(f"{'═'*55}")

    final = graph.invoke(initial)
    return final["answer"]
