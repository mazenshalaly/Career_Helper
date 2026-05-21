"""
app.py — Streamlit GUI for Career Compass Mini
Run with: streamlit run app.py

Fixes applied vs original:
  1. st.form wraps the chat input so Enter + button share ONE submit event.
  2. Two-phase send (capture → rerun → execute) prevents duplicate API calls.
  3. is_processing flag disables the Send button while the agent is running.
  4. input_key rotation forces the text box to clear after each send.
  5. finally block always lowers the processing gate (handles 503s cleanly).
  6. Friendly 503 / high-demand error message shown; no automatic retry.
  7. pending_query dedup guard: never appends the same user bubble twice.
  8. tmp_path scoped before try so the finally unlink never raises NameError.
"""

import streamlit as st
import os
import tempfile
from datetime import datetime

from memory import init_db, load_profile, save_profile, recent_sessions
from graph import run
from rag import ingest_pdf, ingest_text, has_resume

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Career Compass Mini",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;1,9..40,300&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0f0f14;
    border-right: 1px solid rgba(255,255,255,0.06);
}
[data-testid="stSidebar"] * { color: #c8c8d8 !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] strong {
    color: #ffffff !important;
    font-family: 'Syne', sans-serif !important;
}
[data-testid="stSidebar"] .stTextInput input,
[data-testid="stSidebar"] .stNumberInput input,
[data-testid="stSidebar"] .stTextArea textarea {
    background: #1a1a24 !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: #ffffff !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] .stTextInput input:focus,
[data-testid="stSidebar"] .stNumberInput input:focus,
[data-testid="stSidebar"] .stTextArea textarea:focus {
    border-color: #7c6df0 !important;
    box-shadow: 0 0 0 2px rgba(124,109,240,0.2) !important;
}

/* ── Main area ── */
.main .block-container { max-width: 900px; padding-top: 2rem; }

/* ── Hero ── */
.hero-wrap {
    background: linear-gradient(135deg, #1e1533 0%, #12122a 60%, #0d1f3c 100%);
    border: 1px solid rgba(124,109,240,0.25);
    border-radius: 16px;
    padding: 2.5rem 2rem 2rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-wrap::before {
    content: '';
    position: absolute; top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(124,109,240,0.18) 0%, transparent 70%);
    border-radius: 50%; pointer-events: none;
}
.hero-wrap::after {
    content: '';
    position: absolute; bottom: -40px; left: -40px;
    width: 160px; height: 160px;
    background: radial-gradient(circle, rgba(56,189,248,0.12) 0%, transparent 70%);
    border-radius: 50%; pointer-events: none;
}
.hero-title {
    font-family: 'Syne', sans-serif; font-size: 2rem; font-weight: 800;
    color: #ffffff; margin: 0 0 0.4rem; letter-spacing: -0.5px;
}
.hero-sub  { font-size: 0.9rem; color: #8888aa; margin: 0; font-weight: 300; }
.hero-pills { display: flex; gap: 0.5rem; margin-top: 1rem; flex-wrap: wrap; }
.hero-pill {
    background: rgba(124,109,240,0.15);
    border: 1px solid rgba(124,109,240,0.3);
    color: #a99ff5; font-size: 0.7rem; font-weight: 600;
    padding: 0.2rem 0.65rem; border-radius: 20px;
    letter-spacing: 0.5px; text-transform: uppercase;
}

/* ── Chat bubbles ── */
.msg-wrap { margin-bottom: 1.25rem; animation: fadeUp 0.25s ease; }
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}
.msg-user { display: flex; justify-content: flex-end; }
.msg-user .bubble {
    background: linear-gradient(135deg, #3730a3 0%, #5b21b6 100%);
    color: #fff; border-radius: 18px 18px 4px 18px;
    padding: 0.85rem 1.1rem; max-width: 75%;
    font-size: 0.92rem; line-height: 1.55;
    box-shadow: 0 4px 20px rgba(55,48,163,0.35);
}
.msg-user .avatar {
    width: 32px; height: 32px; background: #4c1d95; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.85rem; margin-left: 0.6rem; flex-shrink: 0; align-self: flex-end;
}
.msg-bot { display: flex; justify-content: flex-start; align-items: flex-start; }
.msg-bot .avatar {
    width: 32px; height: 32px;
    background: linear-gradient(135deg, #7c6df0, #38bdf8); border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.85rem; margin-right: 0.6rem; flex-shrink: 0; margin-top: 2px;
}
.msg-bot .bubble {
    background: #16161f; border: 1px solid rgba(255,255,255,0.07);
    color: #dde0ef; border-radius: 4px 18px 18px 18px;
    padding: 0.85rem 1.1rem; max-width: 82%;
    font-size: 0.92rem; line-height: 1.6;
    box-shadow: 0 2px 12px rgba(0,0,0,0.3);
}
.msg-meta { display: flex; gap: 0.4rem; margin-top: 0.55rem; flex-wrap: wrap; }
.badge {
    display: inline-flex; align-items: center; gap: 0.25rem;
    font-size: 0.68rem; font-weight: 600;
    padding: 0.18rem 0.55rem; border-radius: 20px; letter-spacing: 0.3px;
}
.badge-rag    { background: rgba(34,197,94,0.15);  border: 1px solid rgba(34,197,94,0.3);   color: #4ade80; }
.badge-search { background: rgba(56,189,248,0.15); border: 1px solid rgba(56,189,248,0.3);  color: #38bdf8; }
.badge-ts     { background: rgba(148,163,184,0.1); border: 1px solid rgba(148,163,184,0.15); color: #94a3b8; }

/* ── Input ── */
.stTextInput input {
    border-radius: 12px !important;
    border: 1px solid rgba(124,109,240,0.3) !important;
    background: #0f0f18 !important; color: #ffffff !important;
    padding: 0.75rem 1rem !important; font-size: 0.95rem !important;
    transition: border-color 0.2s, box-shadow 0.2s;
}
.stTextInput input:focus {
    border-color: #7c6df0 !important;
    box-shadow: 0 0 0 3px rgba(124,109,240,0.2) !important;
}

/* ── Buttons ── */
.stButton button {
    border-radius: 10px !important; font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important; transition: all 0.2s !important;
}
.stButton button[kind="primary"], .stButton button:first-child {
    background: linear-gradient(135deg, #7c6df0, #5b21b6) !important;
    border: none !important; color: white !important;
}
.stButton button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 15px rgba(124,109,240,0.4) !important;
}

/* ── Empty state ── */
.empty-state { text-align: center; padding: 4rem 2rem; color: #4a4a6a; }
.empty-state .icon { font-size: 3rem; margin-bottom: 1rem; }
.empty-state h3 {
    font-family: 'Syne', sans-serif; font-weight: 700;
    font-size: 1.2rem; color: #6a6a8a; margin-bottom: 0.5rem;
}
.empty-state p { font-size: 0.85rem; line-height: 1.6; }
.empty-prompts { display: flex; flex-wrap: wrap; gap: 0.5rem; justify-content: center; margin-top: 1.5rem; }
.empty-prompt {
    background: #16161f; border: 1px solid rgba(124,109,240,0.2);
    border-radius: 20px; padding: 0.4rem 0.9rem;
    font-size: 0.78rem; color: #8888aa;
}

/* ── Sidebar history ── */
.hist-item {
    background: rgba(255,255,255,0.04); border-radius: 8px;
    padding: 0.45rem 0.6rem; margin-bottom: 0.35rem;
    font-size: 0.72rem; line-height: 1.4;
    border-left: 2px solid #7c6df0;
}
.hist-item .hist-ts { color: #666688; font-size: 0.65rem; }
.hist-item .hist-q  { color: #b0b0cc; margin-top: 0.1rem; }

/* ── Profile card ── */
.profile-card {
    background: rgba(124,109,240,0.08);
    border: 1px solid rgba(124,109,240,0.2);
    border-radius: 10px; padding: 0.75rem; margin-bottom: 0.5rem;
}
.profile-card .p-name { font-family: 'Syne', sans-serif; font-weight: 700; color: #fff !important; font-size: 0.95rem; }
.profile-card .p-detail { font-size: 0.72rem; color: #8888aa !important; margin-top: 0.15rem; }

hr { border-color: rgba(255,255,255,0.06) !important; }
.scroll-anchor { height: 1px; }
.stSpinner > div { border-top-color: #7c6df0 !important; }
</style>
""", unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "messages":      [],
        "user_id":       "default",
        "profile_setup": False,
        "resume_ingested": False,
        # --- duplicate-prevention state ---
        "is_processing": False,   # True while run() is in-flight
        "pending_query": None,    # query text carried across the rerun boundary
        "input_key":     0,       # incremented to force text-box visual reset
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()
init_db()


# ── Helper: switch user ────────────────────────────────────────────────────────
def _switch_user(new_id: str):
    st.session_state.user_id       = new_id
    st.session_state.messages      = []
    st.session_state.profile_setup = False
    st.session_state.is_processing = False
    st.session_state.pending_query = None
    st.session_state.resume_ingested = has_resume(new_id)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        "<h1 style='font-family:Syne,sans-serif;font-size:1.4rem;margin-bottom:0'>🧭 Career Compass</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='font-size:0.72rem;color:#666688;margin-top:0.2rem'>AI-Powered Career Advisor</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # ── User ID ──────────────────────────────────────────────────────────────
    st.markdown("**👤 User ID**")
    new_uid = st.text_input(
        "user_id_input",
        value=st.session_state.user_id,
        label_visibility="collapsed",
        placeholder="e.g. alice123",
    )
    if new_uid.strip() and new_uid.strip() != st.session_state.user_id:
        _switch_user(new_uid.strip())
        st.rerun()

    st.markdown("---")

    # ── Profile ───────────────────────────────────────────────────────────────
    st.markdown("**📋 Profile**")
    profile = load_profile(st.session_state.user_id)

    if profile and not st.session_state.profile_setup:
        skills_preview = ", ".join(profile.get("skills", [])[:3])
        if len(profile.get("skills", [])) > 3:
            skills_preview += " …"
        st.markdown(
            f"""
            <div class="profile-card">
                <div class="p-name">👋 {profile.get('name', st.session_state.user_id)}</div>
                <div class="p-detail">🎯 {skills_preview or '—'}</div>
                <div class="p-detail">🏫 {profile.get('education','—')} · {profile.get('exp_years',0)} yrs exp</div>
                <div class="p-detail">📍 {profile.get('location','—')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("✏️ Edit Profile", use_container_width=True):
            st.session_state.profile_setup = True
            st.rerun()

    elif not profile and not st.session_state.profile_setup:
        st.warning("No profile found.")
        if st.button("📝 Create Profile", use_container_width=True):
            st.session_state.profile_setup = True
            st.rerun()

    if st.session_state.profile_setup:
        with st.form("profile_form", clear_on_submit=False):
            st.markdown("**Setup Profile**")
            name      = st.text_input("Full Name",     value=profile.get("name", "")       if profile else "")
            skills    = st.text_area("Skills (comma-separated)",
                                     value=", ".join(profile.get("skills", [])) if profile else "",
                                     height=80)
            exp_years = st.number_input("Years of Experience", min_value=0, max_value=50,
                                        value=int(profile.get("exp_years", 0)) if profile else 0)
            education = st.text_input("Education",     value=profile.get("education", "")  if profile else "")
            roles     = st.text_input("Target Roles (comma-separated)",
                                      value=", ".join(profile.get("roles", [])) if profile else "")
            location  = st.text_input("Preferred Location", value=profile.get("location", "") if profile else "")

            col_s, col_c = st.columns(2)
            with col_s:
                submitted = st.form_submit_button("💾 Save",   use_container_width=True)
            with col_c:
                cancelled = st.form_submit_button("✕ Cancel", use_container_width=True)

            if submitted:
                if not name.strip():
                    st.error("Name is required.")
                else:
                    profile_data = {
                        "name":      name.strip(),
                        "skills":    [s.strip() for s in skills.split(",")  if s.strip()],
                        "exp_years": int(exp_years),
                        "education": education.strip(),
                        "roles":     [r.strip() for r in roles.split(",")   if r.strip()],
                        "location":  location.strip(),
                    }
                    try:
                        save_profile(st.session_state.user_id, profile_data)
                        st.session_state.profile_setup = False
                        st.success("✅ Profile saved!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to save profile: {e}")

            if cancelled:
                st.session_state.profile_setup = False
                st.rerun()

    st.markdown("---")

    # ── Resume upload ─────────────────────────────────────────────────────────
    st.markdown("**📄 Upload Resume**")
    uploaded_file = st.file_uploader(
        "resume_uploader",
        type=["pdf", "txt"],
        label_visibility="collapsed",
        help="Upload a PDF or plain-text resume to enable RAG retrieval",
    )

    if uploaded_file is not None:
        ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
        if ext not in ("pdf", "txt"):
            st.error("Only PDF and TXT files are supported.")
        else:
            with st.spinner("Ingesting resume…"):
                tmp_path = None          # defined before try so finally never raises NameError
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                        tmp.write(uploaded_file.getvalue())
                        tmp_path = tmp.name

                    if ext == "pdf":
                        chunks = ingest_pdf(tmp_path, st.session_state.user_id)
                    else:
                        text   = uploaded_file.getvalue().decode("utf-8")
                        chunks = ingest_text(text, st.session_state.user_id)

                    st.session_state.resume_ingested = True
                    st.success(f"✅ {chunks} chunks stored from *{uploaded_file.name}*")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")
                finally:
                    if tmp_path:
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass

    if st.session_state.resume_ingested:
        st.info("📚 Resume loaded — RAG is active")

    st.markdown("---")

    # ── Session history ───────────────────────────────────────────────────────
    st.markdown("**📊 Recent Sessions**")
    sessions = recent_sessions(st.session_state.user_id, 5)
    if sessions:
        for s in sessions:
            icons = ("📄 " if s.get("rag_chunks") else "") + ("🔍 " if s.get("search_used") else "")
            ts    = str(s.get("ts", ""))[:16]
            q     = str(s.get("query", ""))
            q_trunc = (q[:48] + "…") if len(q) > 48 else q
            st.markdown(
                f'<div class="hist-item"><div class="hist-ts">{icons}{ts}</div>'
                f'<div class="hist-q">{q_trunc}</div></div>',
                unsafe_allow_html=True,
            )
    else:
        st.caption("No sessions yet — ask your first question!")

    st.markdown("---")
    st.markdown(
        "<p style='font-size:0.65rem;color:#44445a;line-height:1.5'>"
        "🧠 Gemini 2.5 Flash-Lite &nbsp;·&nbsp; Pinecone RAG<br>"
        "🔍 Tavily Search &nbsp;·&nbsp; SQLite Memory</p>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ══════════════════════════════════════════════════════════════════════════════

# Hero
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-title">🧭 Career Compass Mini</div>
        <div class="hero-sub">Your AI-powered career advisor — RAG + Live Search + Long-term Memory</div>
        <div class="hero-pills">
            <span class="hero-pill">Resume-aware</span>
            <span class="hero-pill">Live web search</span>
            <span class="hero-pill">Personalized</span>
            <span class="hero-pill">Multi-user</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Chat history ───────────────────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown(
        """
        <div class="empty-state">
            <div class="icon">💼</div>
            <h3>Ready to explore your career path?</h3>
            <p>Ask me anything — from job opportunities to skill gaps,<br>salary negotiation to interview prep.</p>
            <div class="empty-prompts">
                <span class="empty-prompt">What jobs am I qualified for?</span>
                <span class="empty-prompt">What skills should I learn next?</span>
                <span class="empty-prompt">Find me remote data science jobs</span>
                <span class="empty-prompt">Review my resume strengths</span>
                <span class="empty-prompt">How do I negotiate a salary?</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            # HTML-escape user content to prevent injection
            safe = (msg["content"]
                    .replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                    .replace("\n", "<br>"))
            st.markdown(
                f'<div class="msg-wrap msg-user">'
                f'<div class="bubble">{safe}</div>'
                f'<div class="avatar">👤</div></div>',
                unsafe_allow_html=True,
            )
        else:
            badges = ""
            if msg.get("rag_chunks"):
                badges += f'<span class="badge badge-rag">📄 {msg["rag_chunks"]} RAG chunks</span>'
            if msg.get("search_used"):
                badges += '<span class="badge badge-search">🔍 Web search</span>'
            if msg.get("ts"):
                badges += f'<span class="badge badge-ts">{msg["ts"]}</span>'

            meta_html = f'<div class="msg-meta">{badges}</div>' if badges else ""

            safe = (msg["content"]
                    .replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                    .replace("\n", "<br>"))
            st.markdown(
                f'<div class="msg-wrap msg-bot">'
                f'<div class="avatar">🧭</div>'
                f'<div class="bubble">{safe}{meta_html}</div></div>',
                unsafe_allow_html=True,
            )

st.markdown('<div class="scroll-anchor" id="bottom"></div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# INPUT AREA  — all three fixes live here
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")

# FIX 1 ─ st.form with clear_on_submit=True
#   • Wrapping in a form means Enter-key and the submit button share exactly
#     ONE submit event per user action. There is no stTextInput onChange event
#     that could fire separately and trigger a second API call.
#   • clear_on_submit=True tells Streamlit to wipe all widgets inside the form
#     after the form is submitted, giving instant visual feedback.

with st.form("chat_form", clear_on_submit=True):
    col_input, col_send, col_clear = st.columns([6, 1, 1])

    with col_input:
        # FIX 3 ─ rotating key forces Streamlit to recreate the widget
        #   clear_on_submit handles the normal case; the rotating key is a
        #   belt-and-suspenders guard that works even on rapid successive sends.
        user_query = st.text_input(
            "query_box",
            placeholder="Ask me anything about your career…",
            label_visibility="collapsed",
            key=f"query_input_{st.session_state.input_key}",
        )

    with col_send:
        # FIX 2 ─ button label and disabled state reflect is_processing
        send_btn = st.form_submit_button(
            "⏳ Wait…" if st.session_state.is_processing else "Send ↑",
            use_container_width=True,
            type="primary",
            disabled=st.session_state.is_processing,   # no double-clicks while running
        )

    with col_clear:
        clear_btn = st.form_submit_button("🗑️", use_container_width=True)


# ── Handle clear ───────────────────────────────────────────────────────────────
# Checked first so a clear can never race with an in-flight send.
if clear_btn:
    st.session_state.messages      = []
    st.session_state.pending_query = None
    st.session_state.is_processing = False
    st.rerun()


# ── Stage 1: capture query and raise the gate ──────────────────────────────────
# Runs on the FIRST rerun after the user presses Enter / clicks Send.
# We do nothing slow here — just store the query and flip is_processing, then
# immediately rerun. On that rerun the UI redraws with the button disabled
# BEFORE Stage 2 blocks the thread with the API call.
if send_btn and not clear_btn and user_query and user_query.strip() and not st.session_state.is_processing:
    st.session_state.pending_query = user_query.strip()
    st.session_state.is_processing = True
    st.session_state.input_key    += 1     # rotate → visual clear of the text box
    st.rerun()


# ── Stage 2: execute the API call ─────────────────────────────────────────────
# Runs on the rerun where is_processing=True and pending_query is set.
# By this point the UI has already redrawn with the disabled button.
if st.session_state.is_processing and st.session_state.pending_query:
    query = st.session_state.pending_query

    # Dedup guard: only append user bubble if it isn't already the last message.
    # This prevents a double bubble if Streamlit somehow runs Stage 2 twice.
    if (not st.session_state.messages
            or st.session_state.messages[-1].get("content") != query
            or st.session_state.messages[-1].get("role") != "user"):
        st.session_state.messages.append({"role": "user", "content": query})

    with st.spinner("Thinking…"):
        try:
            answer = run(st.session_state.user_id, query)

            recent      = recent_sessions(st.session_state.user_id, 1)
            rag_chunks  = recent[0].get("rag_chunks", 0)   if recent else 0
            search_used = recent[0].get("search_used", False) if recent else False

            st.session_state.messages.append({
                "role":        "assistant",
                "content":     answer,
                "rag_chunks":  rag_chunks,
                "search_used": search_used,
                "ts":          datetime.now().strftime("%H:%M"),
            })

        except Exception as e:
            err_str = str(e)

            # FIX 4 ─ friendly 503 / high-demand message; no automatic retry.
            # The gate is lowered in finally so the user can simply click Send
            # again manually after waiting — there is no automatic re-submission.
            if ("503" in err_str
                    or "high demand"  in err_str.lower()
                    or "overloaded"   in err_str.lower()
                    or "unavailable"  in err_str.lower()):
                friendly = (
                    "⚠️ **Gemini is currently experiencing high demand.**\n\n"
                    "Please wait about 30 seconds, then click **Send ↑** to try again. "
                    "Your question has been preserved — just re-type or copy it from above."
                )
            else:
                friendly = (
                    "❌ **Something went wrong.**\n\n"
                    f"```\n{err_str}\n```\n\n"
                    "Please try again or check your configuration."
                )

            st.session_state.messages.append({
                "role":        "assistant",
                "content":     friendly,
                "rag_chunks":  0,
                "search_used": False,
                "ts":          datetime.now().strftime("%H:%M"),
            })

        finally:
            # Always lower the gate — whether success, 503, or any other error.
            # This re-enables the Send button on the next rerun.
            st.session_state.is_processing = False
            st.session_state.pending_query = None

    st.rerun()   # final rerun: renders the answer with the button re-enabled


# ── Keyboard hint ──────────────────────────────────────────────────────────────
st.markdown(
    "<p style='text-align:center;font-size:0.72rem;color:#33334a;margin-top:0.5rem'>"
    "Press <kbd>Enter</kbd> or click <strong>Send ↑</strong> &nbsp;·&nbsp; "
    "🗑️ clears the chat</p>",
    unsafe_allow_html=True,
)