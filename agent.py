"""
agent.py — Career Compass Mini CLI.

Usage:
  python agent.py                         # interactive session
  python agent.py --user alice            # named user (separate memory)
  python agent.py --ingest cv.pdf         # ingest resume PDF then chat
  python agent.py --query "find ML jobs" # single shot, no interaction
"""

import argparse
import os
import sys


def _banner():
    print("""
╔═══════════════════════════════════════════════════════╗
║        🧭  Career Compass Mini                        ║
║   Gemini 2.5 Flash-Lite · Pinecone RAG · Tavily       ║
║   1 LLM call per query — free-tier safe               ║
╚═══════════════════════════════════════════════════════╝""")


def _check_env():
    if not os.path.exists(".env"):
        print(
            "\n  ❌  No .env file found.\n"
            "      cp .env.example .env  then fill in your keys.\n"
        )
        sys.exit(1)


def _setup_profile(user_id: str):
    """Prompt new users for basic profile info and save to SQLite."""
    from memory import save_profile
    print("\n  Let's set up your profile (press Enter to skip any field).\n")
    name  = input("  Your name: ").strip()
    skills_raw = input("  Your skills (comma-separated): ").strip()
    exp   = input("  Years of experience (number): ").strip()
    edu   = input("  Education (e.g. BSc Computer Science): ").strip()
    roles = input("  Target job roles (comma-separated): ").strip()
    loc   = input("  Preferred location (e.g. remote, Cairo): ").strip()

    save_profile(user_id, {
        "name":      name,
        "skills":    [s.strip() for s in skills_raw.split(",") if s.strip()],
        "exp_years": int(exp) if exp.isdigit() else 0,
        "education": edu,
        "roles":     [r.strip() for r in roles.split(",") if r.strip()],
        "location":  loc,
    })
    print("\n  ✅ Profile saved.\n")


def _ingest_resume(path: str, user_id: str):
    """Ingest a resume PDF or text file into Pinecone."""
    from rag import ingest_pdf, ingest_text

    if not os.path.exists(path):
        print(f"  ❌ File not found: {path}")
        sys.exit(1)

    print(f"  📄 Ingesting {path}…")
    if path.lower().endswith(".pdf"):
        n = ingest_pdf(path, user_id)
    else:
        text = open(path, encoding="utf-8").read()
        n = ingest_text(text, user_id)
    print(f"  ✅ {n} chunks stored in Pinecone for user '{user_id}'.\n")


def interactive(user_id: str):
    from memory import init_db, load_profile, recent_sessions
    from graph import run

    _banner()
    init_db()

    profile = load_profile(user_id)
    if profile:
        print(f"\n  👋 Welcome back, {profile.get('name') or user_id}!")
        skills = ", ".join(profile.get("skills", [])[:5])
        print(f"     Skills: {skills}")
    else:
        print(f"\n  👋 Welcome! User ID: {user_id}")
        ans = input("  Set up your profile now? [y/N]: ").strip().lower()
        if ans == "y":
            _setup_profile(user_id)

    print("\n  Commands:  history | ingest <file> | profile | quit")
    print("  Ask me about jobs, skills, courses, career advice…\n")

    while True:
        try:
            raw = input("  You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  Goodbye! 👋\n")
            break

        if not raw:
            continue

        if raw.lower() in ("quit", "exit", "q"):
            print("  Goodbye! 👋\n")
            break

        # ── built-in commands ──────────────────────────────────
        if raw.lower() == "history":
            sessions = recent_sessions(user_id)
            if not sessions:
                print("  No history yet.\n")
            else:
                print(f"\n  📚 Last {len(sessions)} session(s):")
                for s in sessions:
                    flag = "🔍" if s["search_used"] else "  "
                    rag  = f"📄{s['rag_chunks']}" if s["rag_chunks"] else "  "
                    print(f"  {flag}{rag} [{s['ts'][:16]}] {s['query'][:55]}")
                print()
            continue

        if raw.lower() == "profile":
            p = load_profile(user_id)
            if p:
                print(f"\n  👤 Profile for '{user_id}':")
                for k, v in p.items():
                    if k != "user_id":
                        print(f"     {k}: {v}")
            else:
                print("  No profile saved yet.")
            print()
            continue

        if raw.lower().startswith("ingest "):
            path = raw[7:].strip()
            _ingest_resume(path, user_id)
            continue

        # ── agent query ────────────────────────────────────────
        print()
        try:
            answer = run(user_id, raw)
        except Exception as e:
            print(f"  ❌ Error: {e}\n")
            continue

        print("\n" + "─" * 55)
        print(answer)
        print("─" * 55 + "\n")


def single(user_id: str, query: str, ingest_path: str = None):
    from memory import init_db
    from graph import run

    _banner()
    init_db()

    if ingest_path:
        _ingest_resume(ingest_path, user_id)

    print()
    answer = run(user_id, query)
    print("\n" + "═" * 55)
    print(answer)
    print("═" * 55 + "\n")


def main():
    _check_env()

    p = argparse.ArgumentParser(description="Career Compass Mini")
    p.add_argument("--user",   default="default", help="User ID for memory")
    p.add_argument("--query",  default=None,       help="Single query then exit")
    p.add_argument("--ingest", default=None,       help="PDF/txt to ingest first")
    args = p.parse_args()

    if args.query:
        single(args.user, args.query, args.ingest)
    else:
        if args.ingest:
            from memory import init_db
            init_db()
            _ingest_resume(args.ingest, args.user)
        interactive(args.user)


if __name__ == "__main__":
    main()
