"""Streamlit UI components: sidebar, header, chat stream, citations, and source inspector."""

from __future__ import annotations

from pathlib import Path
import html
import re
import time

import streamlit as st

from config import CITE_RE, GEMINI_MODEL, GEMINI_PRESETS, MODEL, MODEL_PRESETS, STYLES, TOP_K
from llm import (
    clean_key,
    condense,
    detect_provider,
    explain,
    generate_followups,
    get_active_credentials,
    get_client,
    get_stored_keys,
    stream_answer,
    strip_think,
    test_connection,
    wrap,
)
from rag import (
    compare_hits,
    compute_grounding,
    ingest,
    is_compare,
    is_overview,
    overview_hits,
    retrieve,
    tokenize,
)
from state import (
    active_messages,
    clear_conversation,
    clear_library,
    inspect_sources,
    new_chat,
    new_id,
    open_chat,
    regenerate,
    remove_doc,
    save_chats,
)
from theme import PALETTES, documind_svg, resolve_theme


def location(s: dict) -> str:
    return s["doc"] + (f", page {s['page']}" if s.get("page") else "")


def cite_html(text: str, sources, mid: str) -> str:
    safe = text.replace("<", "&lt;").replace("$", "\\$")
    by_n = {s["n"]: s for s in sources or []}

    def chip(n: int) -> str:
        s = by_n.get(n)
        if not s:
            return f"[{n}]"
        snippet = re.sub(r"\s+", " ", s["text"][:240])
        tip = html.escape(f"{location(s)}: {snippet}...", quote=True)
        return f'<a class="cite" href="#src-{mid}-{n}" title="{tip}">{n}</a>'

    def rep(m) -> str:
        return "".join(chip(int(x)) for x in re.split(r"\s*[,;]\s*", m.group(1)))

    return CITE_RE.sub(rep, safe)


def highlight(text: str, terms) -> str:
    terms = sorted({t for t in terms if len(t) >= 3}, key=len, reverse=True)
    if not terms:
        return html.escape(text)
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")\w*", re.IGNORECASE)
    out, last = [], 0
    for m in pattern.finditer(text):
        out.append(html.escape(text[last:m.start()]))
        out.append(f"<mark>{html.escape(m.group(0))}</mark>")
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


@st.dialog("Source passage", width="large")
def open_source_dialog(s: dict) -> None:
    st.markdown(f"**[{s['n']}] {html.escape(location(s))}**")
    chunks = st.session_state.chunks
    ci = s.get("chunk_i")
    if isinstance(ci, int) and 0 <= ci < len(chunks):
        doc_id = chunks[ci]["doc_id"]
        if ci > 0 and chunks[ci - 1]["doc_id"] == doc_id:
            with st.expander("Previous passage"):
                st.text(wrap(chunks[ci - 1]["text"], width=85))
        st.text(wrap(chunks[ci]["text"], width=85))
        if ci + 1 < len(chunks) and chunks[ci + 1]["doc_id"] == doc_id:
            with st.expander("Next passage"):
                st.text(wrap(chunks[ci + 1]["text"], width=85))
    else:
        st.text(wrap(s["text"], width=85))


def render_source_cards(sources, meta: dict, mid: str) -> None:
    terms = tokenize(meta.get("query", ""))
    for s in sources:
        pct = int(round(max(0.0, min(1.0, s["score"])) * 100))
        body = s["text"][:650].replace("\n", " ")
        more = "..." if len(s["text"]) > 650 else ""
        badge = "Overview" if s.get("match") == ["overview"] else f"{pct}%"
        loc_html = html.escape(location(s))

        with st.container(border=True):
            st.markdown(f'<div class="ev-anchor" id="src-{mid}-{s["n"]}"></div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="src-stripe"></div>'
                f'<div class="src-head">'
                f'<span class="src-title" title="{loc_html}"><span class="src-num">{s["n"]}</span>{loc_html}</span>'
                f'<span class="src-badge">{badge}</span></div>'
                f'<div class="src-snippet">{highlight(body, terms)}{more}</div>',
                unsafe_allow_html=True,
            )
            if st.button("View full", key=f"full_{mid}_{s['n']}", icon=":material/open_in_full:", type="tertiary"):
                open_source_dialog(s)


QUICK_ACTIONS = {
    "Executive summary": ("Give a crisp executive summary of the indexed documents with key takeaways.", False),
    "Key facts & metrics": ("List the concrete facts, dates, metrics, and technical skills across the documents.", False),
    "Compare documents": ("Compare all indexed documents side by side, highlighting similarities and key differences.", True),
    "Study Q&A": ("Create 5 focused question-and-answer study flashcards grounded in the documents.", False),
}


def render_capabilities() -> None:
    st.markdown(
        '<div class="dm-cap-grid">'
        '<div class="dm-cap-card">'
        '<div class="dm-cap-title">Attach directly in chat</div>'
        '<div class="dm-cap-desc">Drop PDF, DOCX, TXT, or Markdown files in the message bar to index and analyze right away.</div>'
        '</div>'
        '<div class="dm-cap-card">'
        '<div class="dm-cap-title">Hybrid search &amp; rerank</div>'
        '<div class="dm-cap-desc">Combines local semantic embeddings, BM25 keyword matching, MMR diversity, and Groq reranking.</div>'
        '</div>'
        '<div class="dm-cap-card">'
        '<div class="dm-cap-title">Verified citations</div>'
        '<div class="dm-cap-desc">Click inline citation badges to inspect highlighted passages, groundedness score, and full context.</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_quick_actions() -> str | None:
    docs_count = len(st.session_state.docs)
    opts = [label for label, (_, needs_multi) in QUICK_ACTIONS.items() if not needs_multi or docs_count >= 2]
    picked = st.pills(
        "Quick actions",
        opts,
        label_visibility="collapsed",
        key=f"qa_{st.session_state.sg_ver}",
    )
    if picked:
        st.session_state.sg_ver += 1
        return QUICK_ACTIONS[picked][0]
    return None


@st.dialog("Indexed documents", width="large")
def open_library_dialog() -> None:
    docs = st.session_state.docs
    if not docs:
        st.info("No documents indexed yet.", icon=":material/folder_off:")
        return
    doc_ids = list(docs)
    if len(doc_ids) > 1:
        sel = st.selectbox(
            "Document",
            doc_ids,
            format_func=lambda i: f"{docs[i]['name']} ({docs[i]['passages']} passages)",
            key="lib_doc_sel",
        )
    else:
        sel = doc_ids[0]
        st.markdown(f"**{html.escape(docs[sel]['name'])}**")

    doc_chunks = [c for c in st.session_state.chunks if c["doc_id"] == sel]
    total_chars = sum(len(c["text"]) for c in doc_chunks)
    d = docs[sel]
    st.caption(f"{d['pages']} pages | {d['passages']} passages | {total_chars:,} chars")
    fq = st.text_input("Filter passages", placeholder="Search inside this document...", key="lib_filter").strip()
    terms = tokenize(fq) if fq else []
    matched = [c for c in doc_chunks if not fq or fq.lower() in c["text"].lower()]
    if not matched:
        st.warning("No passages match your filter.")
        return
    for idx, ch in enumerate(matched[:25], 1):
        pg = f"Page {ch['page']}" if ch.get("page") else "Passage"
        with st.container(border=True):
            st.markdown(
                f'<div class="dm-src-top"><strong>{pg} #{idx}</strong></div>'
                f'<div class="src-snippet">{highlight(ch["text"], terms)}</div>',
                unsafe_allow_html=True,
            )
    if len(matched) > 25:
        st.caption(f"Showing first 25 of {len(matched)} matching passages. Refine filter to narrow results.")


def evidence_panel(live=None) -> bool:
    if live is not None:
        sources, meta, mid = live
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**Sources** ({len(sources)})")
                st.space("stretch")
                if st.button("Library", key="ev_lib_live", icon=":material/library_books:", type="tertiary"):
                    open_library_dialog()
            render_source_cards(sources, meta, mid)
        return True

    messages = active_messages()
    answers = [m for m in messages if m["role"] == "assistant" and m.get("sources")]
    if not answers:
        return False

    ids = [m["id"] for m in answers]
    if st.session_state.get("ev_sel") not in ids:
        st.session_state.ev_sel = ids[-1]

    m = next(a for a in answers if a["id"] == st.session_state.ev_sel)
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**Sources** ({len(m['sources'])})")
            st.space("stretch")
            if st.button("Library", key="ev_lib_saved", icon=":material/library_books:", type="tertiary"):
                open_library_dialog()
        if len(ids) > 1:
            questions = {
                msg["id"]: messages[k - 1]["content"]
                for k, msg in enumerate(messages)
                if msg["role"] == "assistant" and k > 0
            }
            st.selectbox(
                "Answer",
                ids,
                key="ev_sel",
                label_visibility="collapsed",
                format_func=lambda i: questions.get(i, "Answer")[:48] + ("..." if len(questions.get(i, "")) > 48 else ""),
            )
        render_source_cards(m["sources"], m.get("meta", {}), m["id"])
    return True


def transcript_markdown() -> str:
    lines = ["# DocuMind conversation", ""]
    user_label = (st.session_state.get("user_name") or "").strip() or "You"
    for m in active_messages():
        who = user_label if m["role"] == "user" else "DocuMind"
        lines += [f"**{who}**", "", m["content"], ""]
        if m.get("sources"):
            lines.append("Sources:")
            for s in m["sources"]:
                lines.append(f"- [{s['n']}] {location(s)}")
            lines.append("")
    return "\n".join(lines)


def _save_api_secret(api_key: str) -> str:
    clean = clean_key(api_key)
    var_name = "GROQ_API_KEY" if detect_provider(clean) == "groq" else "GEMINI_API_KEY"
    sec_dir = Path(__file__).resolve().parent / ".streamlit"
    sec_dir.mkdir(exist_ok=True)
    sec_file = sec_dir / "secrets.toml"
    lines = sec_file.read_text("utf-8").splitlines() if sec_file.exists() else []
    kept = [ln for ln in lines if not ln.strip().startswith(var_name)]
    kept.append(f'{var_name} = "{clean}"')
    sec_file.write_text("\n".join(kept).strip() + "\n", "utf-8")
    return var_name


def _resolved_model(provider: str) -> str:
    default_mdl = GEMINI_MODEL if provider == "gemini" else MODEL
    choice = st.session_state.get(f"model_choice_{provider}") or default_mdl
    if choice == "Custom":
        return (st.session_state.get(f"model_custom_{provider}") or "").strip() or default_mdl
    return choice


def sidebar() -> dict:
    with st.sidebar:
        st.subheader("Documents", icon=":material/folder_open:")
        files = st.file_uploader(
            "Add documents",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}",
            label_visibility="collapsed",
        )
        pref = st.session_state.get("provider_pref") or "Auto"
        provider, key, from_secrets = get_active_credentials(pref)
        if files and st.button("Add to library", type="primary", icon=":material/upload_file:", width="stretch"):
            ingest(get_client(key, provider) if key else None, files, {"model": _resolved_model(provider)})
            st.rerun()

        docs = st.session_state.docs
        for doc_id, d in list(docs.items()):
            with st.container(border=True):
                c1, c2 = st.columns([6, 1], vertical_alignment="center")
                with c1:
                    st.markdown(f"**{html.escape(d['name'])}**")
                    st.caption(f"{d['pages']}p | {d['passages']} passages")
                with c2:
                    st.button(
                        "",
                        key=f"rm_{doc_id}",
                        icon=":material/close:",
                        type="tertiary",
                        on_click=remove_doc,
                        args=(doc_id,),
                        help=f"Remove {d['name']}",
                    )

        scope = None
        if len(docs) > 1:
            picked_docs = st.multiselect(
                "Search in",
                list(docs),
                format_func=lambda i: docs[i]["name"],
                placeholder="All documents",
            )
            scope = set(picked_docs) or None

        if docs:
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Library", key="side_lib_btn", icon=":material/menu_book:", width="stretch"):
                    open_library_dialog()
            with b2:
                with st.popover("Clear", icon=":material/delete_sweep:", width="stretch"):
                    st.write("Remove all documents from this library?")
                    if st.button("Clear every document", type="primary", key="confirm_clear", width="stretch"):
                        clear_library()
                        st.rerun()

        st.subheader("Chats", icon=":material/forum:")
        st.button("New chat", key="new_chat", icon=":material/edit_square:", width="stretch", on_click=new_chat)

        recent = [(cid, c) for cid, c in reversed(st.session_state.chats.items()) if c][:5]
        if recent:
            with st.container(gap=None):
                for cid, chat in recent:
                    label = chat[0]["content"][:38]
                    is_cur = cid == st.session_state.chat_id
                    st.button(
                        f"**{label}**" if is_cur else label,
                        type="tertiary",
                        wrap=False,
                        key=f"chat_{cid}",
                        on_click=open_chat,
                        args=(cid,),
                    )

        if active_messages():
            c1, c2 = st.columns(2)
            with c1:
                st.download_button(
                    "Export",
                    transcript_markdown(),
                    file_name="documind-conversation.md",
                    mime="text/markdown",
                    icon=":material/download:",
                    width="stretch",
                )
            with c2:
                st.button(
                    "Clear",
                    icon=":material/restart_alt:",
                    on_click=clear_conversation,
                    width="stretch",
                )

        with st.expander("Settings", expanded=not key, icon=":material/tune:"):
            stored = get_stored_keys()
            if stored["gemini"] and stored["groq"]:
                st.segmented_control("Provider", ["Auto", "Gemini", "Groq"], key="provider_pref", width="stretch")
                provider, key, from_secrets = get_active_credentials(st.session_state.get("provider_pref") or "Auto")
            entered = clean_key(
                st.text_input(
                    "API key (Gemini or Groq)",
                    type="password",
                    key="api_key_input",
                    placeholder="AQ... or gsk_...",
                    help="Supports Google Gemini (AQ... / AIza...) and Groq (gsk_...) keys.",
                )
            )
            if entered:
                key = entered
                provider = detect_provider(entered)
                from_secrets = False
            prov_label = "Gemini" if provider == "gemini" else "Groq"
            if key:
                src_label = "saved secret" if from_secrets else "session key"
                st.caption(f"Backend: {prov_label} ({src_label})")
            presets = GEMINI_PRESETS if provider == "gemini" else MODEL_PRESETS
            default_mdl = GEMINI_MODEL if provider == "gemini" else MODEL
            choice = st.selectbox("Model", presets, key=f"model_choice_{provider}")
            model = (
                st.text_input("Model ID", key=f"model_custom_{provider}", placeholder=default_mdl).strip() or default_mdl
                if choice == "Custom"
                else choice
            )
            if key:
                b1, b2 = st.columns(2)
                with b1:
                    if st.button("Test API", key="test_api_btn", icon=":material/bolt:", width="stretch"):
                        ok, status_msg, _ = test_connection(key, model, provider)
                        if ok:
                            st.success(status_msg)
                        else:
                            st.error(status_msg)
                with b2:
                    if not from_secrets and st.button("Save key", key="save_key_btn", icon=":material/save:", width="stretch"):
                        var_name = _save_api_secret(key)
                        st.toast(f"Saved {var_name} to .streamlit/secrets.toml", icon=":material/check:")
                        st.rerun()
            st.text_input("Your name", key="user_name", placeholder="User")
            st.segmented_control("Theme", ["Light", "Dark"], key="theme", width="stretch")
            pal = st.selectbox("Color palette", list(PALETTES), key="palette")
            p_tok = resolve_theme(pal, st.session_state.get("theme") or "Light")
            st.markdown(
                f'<div class="dm-swatch-card">'
                f'<div class="dm-swatch-bar"></div>'
                f'<div class="dm-swatch-dots">'
                f'<span style="background:{p_tok["c1"]}"></span>'
                f'<span style="background:{p_tok["accent"]}"></span>'
                f'<span style="background:{p_tok["accent2"]}"></span>'
                f'<span style="background:{p_tok["spark"]}"></span>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
            st.toggle("Remember library & chats", key="persist")

    return {
        "key": key,
        "provider": provider,
        "model": model,
        "user_name": (st.session_state.get("user_name") or "").strip() or "User",
        "style": st.session_state.get("style") or "Balanced",
        "scope": scope,
    }


def header() -> None:
    left, right = st.columns([3, 1.5], vertical_alignment="center")
    n_docs, n_pass = len(st.session_state.docs), len(st.session_state.chunks)
    t = resolve_theme(st.session_state.get("palette") or "Quantum Aubergine", st.session_state.get("theme") or "Light")
    hero_svg = documind_svg(40, "hero", t["c1"], t["accent"], t["accent2"], t["spark"])
    with left:
        if n_docs:
            doc_txt = f"{n_docs} {'document' if n_docs == 1 else 'documents'} | {n_pass} passages"
            meta_html = f'<span class="dm-chip"><span class="dm-chip-dot"></span>{doc_txt}</span>'
        else:
            meta_html = "<span>Upload documents in the sidebar or start chatting below</span>"
        st.markdown(
            f'<div class="dm-head">{hero_svg}'
            f'<div><h1 class="dm-title">DocuMind</h1>'
            f'<div class="dm-meta">{meta_html}</div></div></div>',
            unsafe_allow_html=True,
        )
    with right:
        st.segmented_control("Detail", list(STYLES), key="style", label_visibility="collapsed", width="stretch")
    st.markdown('<div class="dm-rule"></div>', unsafe_allow_html=True)


def render_message(m: dict, is_last: bool) -> None:
    if m["role"] == "user":
        with st.container(key=f"q_{m['id']}"):
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(m["content"].replace("<", "&lt;"))
        return

    with st.container(key=f"ans_{m['id']}"):
        with st.chat_message("assistant", avatar=":material/auto_stories:"):
            if m.get("error"):
                st.error(m["content"], icon=":material/error:")
            else:
                st.markdown(cite_html(m["content"], m.get("sources"), m["id"]), unsafe_allow_html=True)

            with st.container(horizontal=True, vertical_alignment="center"):
                if not m.get("error"):
                    st.feedback("thumbs", key=f"fb_{m['id']}", persist_state="session")
                meta = m.get("meta") or {}
                if meta.get("grounded") is not None and m.get("sources"):
                    st.markdown(f'<span class="dm-ground">Grounded {meta["grounded"]}%</span>', unsafe_allow_html=True)
                parts = []
                if "elapsed_s" in meta:
                    parts.append(f"{meta['elapsed_s']}s")
                if meta.get("model_used"):
                    parts.append(meta["model_used"])
                if "ctx_msgs" in meta and "prompt_tokens" in meta:
                    parts.append(f"{meta['ctx_msgs']} msgs | {meta['prompt_tokens']} tok")
                if parts:
                    st.caption(" | ".join(parts))
                st.space("stretch")
                if m.get("sources"):
                    st.button(
                        "Sources",
                        key=f"ev_{m['id']}",
                        icon=":material/fact_check:",
                        type="tertiary",
                        on_click=inspect_sources,
                        args=(m["id"],),
                    )
                if is_last:
                    st.button(
                        "Regenerate",
                        key=f"rg_{m['id']}",
                        icon=":material/refresh:",
                        type="tertiary",
                        on_click=regenerate,
                    )


def run_turn(client, cfg: dict, prompt: str, ev_box) -> None:
    msgs = active_messages()
    history = list(msgs)
    with st.container(key="q_live"):
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(prompt.replace("<", "&lt;"))

    t0 = time.perf_counter()
    mid = new_id()
    sources, meta, buf, error, followups = [], {}, "", False, []
    has_docs = bool(st.session_state.docs)
    with st.container(key="ans_live"):
        with st.chat_message("assistant", avatar=":material/auto_stories:"):
            try:
                passages = []
                compare_mode = False
                if has_docs:
                    with st.spinner("Searching and ranking passages"):
                        query = condense(client, cfg["model"], history, prompt)
                        compare_mode = is_compare(prompt, cfg["scope"]) or is_compare(query, cfg["scope"])
                        if compare_mode:
                            hits = compare_hits(cfg, query, raw_prompt=prompt)
                        elif is_overview(prompt) or is_overview(query):
                            hits = overview_hits(cfg, question=prompt)
                        else:
                            hits = retrieve(client, cfg, query, raw_prompt=prompt) or overview_hits(cfg, TOP_K, question=prompt)
                        meta = {"query": query, "compare": compare_mode}
                        if hits and hits[0]["match"] == ["overview"]:
                            meta["overview"] = True
                    if hits:
                        passages = [st.session_state.chunks[h["i"]] for h in hits]
                        sources = [
                            {
                                "n": n, "doc": c["doc"], "page": c["page"],
                                "score": h["score"], "match": h["match"],
                                "text": c["text"], "chunk_i": h["i"],
                            }
                            for n, (c, h) in enumerate(zip(passages, hits), 1)
                        ]
                        if ev_box is not None:
                            with ev_box.container():
                                evidence_panel(live=(sources, meta, mid))

                if has_docs and not passages:
                    buf = "No matching passages were found in the selected documents."
                    st.markdown(buf)
                else:
                    ph = st.empty()
                    stream_state: dict = {}
                    for piece in stream_answer(client, cfg, prompt, passages, history, stream_state, compare_mode=compare_mode):
                        buf += piece
                        shown = (
                            (buf.split("<think>")[0].strip() or "Reasoning...")
                            if ("<think>" in buf and "</think>" not in buf)
                            else strip_think(buf)
                        )
                        ph.markdown(cite_html(shown, sources, mid) + '<span class="caret"></span>', unsafe_allow_html=True)
                    buf = strip_think(buf) or "No response returned. Try again or switch models in Settings."
                    ph.markdown(cite_html(buf, sources, mid), unsafe_allow_html=True)
                    meta["ctx_msgs"] = stream_state.get("ctx_msgs", 1)
                    meta["prompt_tokens"] = stream_state.get("prompt_tokens", 0)
                    used_mdl = stream_state.get("model_used", cfg["model"])
                    meta["model_used"] = used_mdl
                    meta["elapsed_s"] = round(max(0.1, time.perf_counter() - t0), 1)
                    if passages:
                        meta["grounded"] = compute_grounding(buf, passages)
                    followups = generate_followups(client, used_mdl, prompt, buf)
            except Exception as e:  # noqa: BLE001
                if buf:
                    buf = buf.strip() + f"\n\n*Response interrupted. {explain(e)}*"
                else:
                    buf, error = explain(e), True
                    st.error(buf, icon=":material/error:")

    msgs.append({"id": new_id(), "role": "user", "content": prompt})
    msgs.append(
        {
            "id": mid, "role": "assistant", "content": buf,
            "sources": sources, "meta": meta, "error": error, "followups": followups,
        }
    )
    cid = st.session_state.chat_id
    st.session_state.chats[cid] = st.session_state.chats.pop(cid)
    save_chats()
    if sources:
        st.session_state.ev_sel = mid
