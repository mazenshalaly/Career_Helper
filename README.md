# 🧭 Career Compass Mini

> **Agentic RAG career assistant — designed for the Gemini free tier**  
> Gemini 2.5 Flash-Lite · Pinecone · Tavily · LangGraph · SQLite

---

## Abstract *(for your paper)*

Career Compass Mini is a lightweight LangGraph-based agent that answers
career questions by combining three sources of context: (1) **RAG** —
semantic retrieval of the user's resume from Pinecone; (2) **live web
search** via Tavily for up-to-date job and course information; and
(3) **persistent memory** in SQLite for user profile and session history.
The entire pipeline makes **exactly one Gemini generate() call per query**,
fitting comfortably within the Gemini free tier (1 000 requests/day on
Flash-Lite). A rule-based orchestrator node eliminates the need for an
LLM-based routing call, further reducing API usage. Evaluation against a
baseline LLM demonstrates that the agent produces more grounded, personalised
answers while maintaining the same per-query latency.

---

## Architecture

```
START
  ↓
[1] orchestrator      ← rule-based, ZERO LLM calls
    decides: needs_rag? needs_search? builds search_query
  ↓
[2] rag_retriever     ← embed query → Pinecone top-K (free embed endpoint)
  ↓
[3] web_searcher      ← Tavily search (only if job/course keywords detected)
  ↓
[4] responder         ← assembles ALL context → ONE Gemini generate() call
                        saves answer to SQLite
  ↓
END

Gemini generate() calls per query : 1
Gemini embed()    calls per query : 1  (free endpoint, unlimited)
Tavily            calls per query : 0 or 1 (keyword-gated)
```

---

## File structure

```
career-compass-mini/
├── .env              ← YOUR KEYS (never commit)
├── .env.example      ← template
├── settings.py       ← all config loaded from .env
├── llm.py            ← Gemini client (generate + embed + retry)
├── memory.py         ← SQLite: user_profile + session_log
├── rag.py            ← Pinecone: ingest resume + retrieve chunks
├── search.py         ← Tavily: live web search
├── graph.py          ← LangGraph 4-node pipeline
├── agent.py          ← interactive CLI
├── baseline.py       ← paper evaluation script
├── requirements.txt
└── data/             ← SQLite DB + eval JSON (auto-created)
```

---

## Setup

### 1 — Install

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2 — API keys (3 required, all free)

```bash
cp .env.example .env
```

| Key | Where to get it | Free tier |
|-----|----------------|-----------|
| `GEMINI_API_KEY` | [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey) | 1 000 req/day (Flash-Lite) |
| `PINECONE_API_KEY` | [app.pinecone.io](https://app.pinecone.io) | 2 GB serverless |
| `TAVILY_API_KEY` | [app.tavily.com](https://app.tavily.com) | 1 000 searches/month |

**Pinecone index:** Create one serverless index in the Pinecone console:
- Name: `career-compass`
- Dimension: `768`
- Metric: `cosine`
- Cloud: `AWS / us-east-1`

(The code creates it automatically if it doesn't exist.)

### 3 — Run

```bash
# Interactive session
python agent.py

# Named user (separate memory + Pinecone namespace)
python agent.py --user alice

# Ingest a resume PDF first, then chat
python agent.py --ingest my_cv.pdf --user alice

# Single query
python agent.py --query "What Python skills do I need for ML engineering?"
```

### 4 — For your paper

```bash
python baseline.py       # generates comparison table + data/eval_results.json
```

---

## LangGraph nodes (for paper Figure 1)

| Node | LLM call? | What it does |
|------|-----------|-------------|
| `orchestrator` | ❌ No | Rule-based routing: sets `needs_rag`, `needs_search`, `search_query` |
| `rag_retriever` | ❌ No (embed only) | Embeds query → Pinecone → returns top-K resume chunks |
| `web_searcher` | ❌ No | Calls Tavily if job/course keywords detected |
| `responder` | ✅ **1 call** | Assembles context → Gemini → saves to SQLite |

---

## SQLite schema (for paper Figure 2)

```sql
CREATE TABLE user_profile (
    user_id    TEXT PRIMARY KEY,
    name       TEXT,
    skills     TEXT,   -- JSON array
    exp_years  INTEGER,
    education  TEXT,
    roles      TEXT,   -- JSON array
    location   TEXT,
    updated_at TEXT
);

CREATE TABLE session_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT,
    query       TEXT,
    rag_chunks  INTEGER,  -- how many Pinecone chunks were retrieved
    search_used INTEGER,  -- 1 if Tavily was called
    answer      TEXT,
    ts          TEXT
);
```

---

## Why only 1 LLM call?

The Gemini free tier allows **1 000 requests/day** on Flash-Lite.
The previous version (Career Compass v2) made 3–4 LLM calls per query
(intent classifier + skill gap analyzer + response generator), which would
exhaust ~250 queries/day. This version:

- Replaces LLM-based routing with a **deterministic keyword router** (orchestrator node)
- Replaces LLM-based skill gap analysis with **Pinecone semantic similarity**
- Sends one rich, pre-assembled prompt to Gemini for the final answer

Result: 1 call/query → **1 000 queries/day** on the free tier.

---

## Paper outline suggestion

```
1. Introduction
   1.1 Problem: LLMs lack personalisation, recency, and memory
   1.2 Proposed solution: 4-node agentic RAG pipeline

2. System Architecture
   2.1 LangGraph workflow (Figure 1 — node diagram)
   2.2 RAG with Pinecone (Figure 2 — embedding flow)
   2.3 Live search with Tavily
   2.4 Persistent memory with SQLite (Figure 3 — schema)

3. API Budget Design
   3.1 Gemini free-tier constraints (1 000 RPD Flash-Lite)
   3.2 One-call-per-query architecture
   3.3 Rule-based orchestrator eliminates routing LLM call

4. Evaluation
   4.1 Baseline: raw Gemini LLM
   4.2 Agent results (Table 1 from baseline.py)
   4.3 Discussion

5. Conclusion & Future Work
```
