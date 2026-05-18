"""
memory.py — SQLite-backed persistent memory.

Two tables:
  user_profile   — skills, experience, education (one row per user)
  session_log    — every query + its answer (for history display + paper trace)
"""

import json
import sqlite3
import os
from datetime import datetime

import settings


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create tables if they don't exist. Safe to call at every startup."""
    os.makedirs(os.path.dirname(settings.DB_PATH), exist_ok=True)
    conn = _conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS user_profile (
            user_id     TEXT PRIMARY KEY,
            name        TEXT DEFAULT '',
            skills      TEXT DEFAULT '[]',
            exp_years   INTEGER DEFAULT 0,
            education   TEXT DEFAULT '',
            roles       TEXT DEFAULT '[]',
            location    TEXT DEFAULT '',
            updated_at  TEXT
        );

        CREATE TABLE IF NOT EXISTS session_log (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     TEXT NOT NULL,
            query       TEXT,
            rag_chunks  INTEGER DEFAULT 0,
            search_used INTEGER DEFAULT 0,
            answer      TEXT,
            ts          TEXT
        );
    """)
    conn.commit()
    conn.close()


# ── Profile ───────────────────────────────────────────────────

def load_profile(user_id: str) -> dict:
    conn = _conn()
    row = conn.execute(
        "SELECT * FROM user_profile WHERE user_id=?", (user_id,)
    ).fetchone()
    conn.close()
    if not row:
        return {}
    return {
        "user_id":   row["user_id"],
        "name":      row["name"],
        "skills":    json.loads(row["skills"]),
        "exp_years": row["exp_years"],
        "education": row["education"],
        "roles":     json.loads(row["roles"]),
        "location":  row["location"],
    }


def save_profile(user_id: str, data: dict) -> None:
    conn = _conn()
    exists = conn.execute(
        "SELECT 1 FROM user_profile WHERE user_id=?", (user_id,)
    ).fetchone()
    now = datetime.now().isoformat()

    if exists:
        conn.execute("""
            UPDATE user_profile
            SET name=?, skills=?, exp_years=?, education=?,
                roles=?, location=?, updated_at=?
            WHERE user_id=?
        """, (
            data.get("name", ""),
            json.dumps(data.get("skills", [])),
            data.get("exp_years", 0),
            data.get("education", ""),
            json.dumps(data.get("roles", [])),
            data.get("location", ""),
            now, user_id,
        ))
    else:
        conn.execute("""
            INSERT INTO user_profile
              (user_id, name, skills, exp_years, education, roles, location, updated_at)
            VALUES (?,?,?,?,?,?,?,?)
        """, (
            user_id,
            data.get("name", ""),
            json.dumps(data.get("skills", [])),
            data.get("exp_years", 0),
            data.get("education", ""),
            json.dumps(data.get("roles", [])),
            data.get("location", ""),
            now,
        ))
    conn.commit()
    conn.close()


# ── Session log ───────────────────────────────────────────────

def log_session(
    user_id: str,
    query: str,
    answer: str,
    rag_chunks: int = 0,
    search_used: bool = False,
) -> None:
    conn = _conn()
    conn.execute("""
        INSERT INTO session_log (user_id, query, rag_chunks, search_used, answer, ts)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (user_id, query, rag_chunks, int(search_used), answer, datetime.now().isoformat()))
    conn.commit()
    conn.close()


def recent_sessions(user_id: str, n: int = 5) -> list[dict]:
    conn = _conn()
    rows = conn.execute(
        """SELECT query, rag_chunks, search_used, answer, ts
           FROM session_log WHERE user_id=?
           ORDER BY ts DESC LIMIT ?""",
        (user_id, n),
    ).fetchall()
    conn.close()
    return [
        {
            "query":       r["query"],
            "rag_chunks":  r["rag_chunks"],
            "search_used": bool(r["search_used"]),
            "answer":      r["answer"],
            "ts":          r["ts"],
        }
        for r in rows
    ]
