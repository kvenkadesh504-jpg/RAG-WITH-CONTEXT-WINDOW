"""DocuMind - Modular Streamlit RAG Workspace (Gemini + Groq)."""

from __future__ import annotations

import streamlit as st

from config import DEFAULT_SUGGESTIONS
from llm import Groq, genai, get_client
from rag import ingest
from state import active_messages, clear_conversation, init_state, load_store, new_id, save_chats
from theme import apply_streamlit_theme, documind_svg, inject_css, resolve_theme
from ui import (
    evidence_panel,
    header,
    render_capabilities,
    render_message,
    render_quick_actions,
    run_turn,
    sidebar,
)

init_state()
pal_name = st.session_state.get("palette") or "Quantum Aubergine"
theme_mode = st.session_state.get("theme") or "Light"
t_init = resolve_theme(pal_name, theme_mode)
page_svg = documind_svg(40, "icon", t_init["c1"], t_init["accent"], t_init["accent2"], t_init["spark"])

st.set_page_config(
    page_title="DocuMind",
    page_icon=page_svg,
    layout="wide",
    initial_sidebar_state="expanded",
)
st.logo(page_svg, size="large")

apply_streamlit_theme()
load_store()
inject_css(pal_name, theme_mode)

if Groq is None and genai is None:
    st.error("Install google-genai or groq to run DocuMind: pip install google-genai groq")
    st.stop()

cfg = sidebar()
header()

has_docs, has_key = bool(st.session_state.docs), bool(cfg["key"])
ready = has_key and bool(cfg["model"])
msgs = active_messages()
has_sources = any(m.get("sources") for m in msgs)

followup_slot = st.bottom.empty()
chat_hint = (
    "Ask about your documents, attach more files, or type 'reset'..."
    if has_docs
    else "Ask anything or attach PDF, DOCX, TXT, or MD files here (type 'reset' to clear)..."
)
typed = st.chat_input(
    chat_hint,
    disabled=not ready,
    accept_file="multiple",
    file_type=["pdf", "docx", "txt", "md"],
    submit_mode="stop",
)
attached_files = list(getattr(typed, "files", None) or []) if typed is not None else []
typed_text = (
    getattr(typed, "text", None) if hasattr(typed, "text") else (typed if isinstance(typed, str) else "")
) or ""
typed_text = typed_text.strip()

if attached_files and ready:
    ingest(get_client(cfg["key"], cfg["provider"]), attached_files, cfg)
    has_docs = bool(st.session_state.docs)
    if not typed_text:
        typed_text = "Summarize the uploaded documents and highlight the main points."

prompt = typed_text or st.session_state.pending
st.session_state.pending = None

last_followups = msgs[-1].get("followups", []) if (msgs and msgs[-1]["role"] == "assistant" and not msgs[-1].get("error")) else []
if not prompt and ready and last_followups:
    fu_key = f"fu_{msgs[-1]['id']}"
    with followup_slot.container():
        picked_fu = st.pills("Follow up", last_followups, label_visibility="collapsed", wrap=False, key=fu_key)
    if picked_fu:
        followup_slot.empty()
        prompt = picked_fu

if has_sources:
    chat_col, ev_col = st.columns([1.65, 1], gap="large")
    ev_box = ev_col.empty()
else:
    chat_col = st.container()
    ev_box = None

with chat_col:
    if not has_key:
        st.info("Add a Gemini or Groq API key under Settings in the sidebar.", icon=":material/key:")
    elif not msgs and not prompt:
        if has_docs:
            st.caption(f"Welcome {cfg['user_name']}. Ask about your documents, run a quick action, or pick a suggested prompt.")
        else:
            st.caption(f"Welcome {cfg['user_name']}. Ask anything below, or attach documents directly in the chat bar.")
            render_capabilities()

    for k, m in enumerate(msgs):
        render_message(m, is_last=(k == len(msgs) - 1 and not prompt))

    if ready and has_docs and not msgs and not prompt:
        qa_slot = st.empty()
        with qa_slot.container():
            picked_qa = render_quick_actions()
        if picked_qa:
            qa_slot.empty()
            prompt = picked_qa

    if ready and has_docs and not msgs and not prompt:
        suggestions_slot = st.empty()
        opts = st.session_state.suggestions or DEFAULT_SUGGESTIONS
        picked = suggestions_slot.pills(
            "Suggested questions",
            opts,
            label_visibility="collapsed",
            key=f"sg_{st.session_state.sg_ver}",
        )
        if picked:
            suggestions_slot.empty()
            st.session_state.sg_ver += 1
            prompt = picked

    if prompt and ready:
        cmd = prompt.strip().lower()
        if cmd == "reset":
            followup_slot.empty()
            clear_conversation()
            st.toast("Memory cleared.", icon=":material/restart_alt:")
            st.rerun()
        elif cmd in ("exit", "quit", "bye"):
            followup_slot.empty()
            msgs.append({"id": new_id(), "role": "user", "content": prompt})
            msgs.append({
                "id": new_id(),
                "role": "assistant",
                "content": f"Thank you for using DocuMind, {cfg['user_name']}. You can keep chatting or upload documents anytime.",
                "sources": [],
                "meta": {},
                "error": False,
                "followups": [],
            })
            save_chats()
            st.rerun()
        else:
            followup_slot.empty()
            run_turn(get_client(cfg["key"], cfg["provider"]), cfg, prompt, ev_box)
            st.rerun()

if ev_box is not None:
    with ev_box.container():
        evidence_panel()
