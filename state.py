"""Session state initialization, disk persistence, and UI action callbacks."""

from __future__ import annotations

import json
import time
import uuid

import numpy as np
import streamlit as st

from config import GEMINI_MODEL, MODEL, STORE_DIR


def init_state() -> None:
    first_id = uuid.uuid4().hex[:12]
    defaults = {
        "palette": "Quantum Aubergine",
        "theme": "Light",
        "style": "Balanced",
        "user_name": "User",
        "provider_pref": "Auto",
        "model_choice_gemini": GEMINI_MODEL,
        "model_choice_groq": MODEL,
        "persist": True,
        "docs": {},
        "chunks": [],
        "emb": None,
        "index_model": None,
        "lex": None,
        "suggestions": [],
        "chats": {first_id: []},
        "chat_id": first_id,
        "pending": None,
        "uploader_key": 0,
        "sg_ver": 0,
        "store_loaded": False,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def active_messages() -> list[dict]:
    chats = st.session_state.chats
    cid = st.session_state.chat_id
    if cid not in chats:
        chats[cid] = []
    return chats[cid]


def new_id() -> str:
    return f"m{time.time_ns()}"


def load_store() -> None:
    if st.session_state.store_loaded:
        return
    st.session_state.store_loaded = True
    meta_p, emb_p = STORE_DIR / "library.json", STORE_DIR / "vectors.npy"
    if meta_p.exists() and emb_p.exists():
        try:
            meta = json.loads(meta_p.read_text("utf-8"))
            emb = np.load(emb_p)
            if emb.shape[0] == len(meta["chunks"]):
                st.session_state.docs = meta["docs"]
                st.session_state.chunks = meta["chunks"]
                st.session_state.emb = emb.astype(np.float32)
                st.session_state.index_model = meta.get("embed_model")
                st.session_state.suggestions = meta.get("suggestions", [])
        except Exception:  # noqa: BLE001
            pass

    chats_p = STORE_DIR / "chats.json"
    if chats_p.exists():
        try:
            saved = json.loads(chats_p.read_text("utf-8"))
            if isinstance(saved, dict) and saved:
                non_empty = {k: v for k, v in saved.items() if isinstance(v, list) and v}
                if non_empty:
                    fresh = uuid.uuid4().hex[:12]
                    non_empty[fresh] = []
                    st.session_state.chats = non_empty
                    st.session_state.chat_id = fresh
        except Exception:  # noqa: BLE001
            pass


def save_store(force: bool = False) -> None:
    if not force and not st.session_state.persist:
        return
    try:
        STORE_DIR.mkdir(exist_ok=True)
        if not st.session_state.chunks:
            for name in ("library.json", "vectors.npy"):
                p = STORE_DIR / name
                if p.exists():
                    p.unlink()
            return
        meta = {
            "embed_model": st.session_state.index_model,
            "docs": st.session_state.docs,
            "chunks": st.session_state.chunks,
            "suggestions": st.session_state.suggestions,
        }
        (STORE_DIR / "library.json").write_text(json.dumps(meta), "utf-8")
        np.save(STORE_DIR / "vectors.npy", st.session_state.emb)
    except Exception as e:  # noqa: BLE001
        st.toast(f"Could not save library: {e}", icon=":material/warning:")


def save_chats(force: bool = False) -> None:
    if not force and not st.session_state.persist:
        return
    try:
        STORE_DIR.mkdir(exist_ok=True)
        non_empty = {k: v for k, v in st.session_state.chats.items() if v}
        chats_p = STORE_DIR / "chats.json"
        if not non_empty:
            if chats_p.exists():
                chats_p.unlink()
            return
        chats_p.write_text(json.dumps(non_empty), "utf-8")
    except Exception:  # noqa: BLE001
        pass


def inspect_sources(mid: str) -> None:
    st.session_state.ev_sel = mid


def new_chat() -> None:
    if active_messages():
        cid = uuid.uuid4().hex[:12]
        st.session_state.chats[cid] = []
        st.session_state.chat_id = cid
        st.session_state.pop("ev_sel", None)


def open_chat(cid: str) -> None:
    st.session_state.chat_id = cid
    st.session_state.pop("ev_sel", None)


def regenerate() -> None:
    msgs = active_messages()
    if msgs and msgs[-1]["role"] == "assistant":
        msgs.pop()
    if msgs and msgs[-1]["role"] == "user":
        st.session_state.pending = msgs.pop()["content"]
    save_chats()


def clear_conversation() -> None:
    msgs = active_messages()
    for m in msgs:
        st.session_state.pop(f"fb_{m['id']}", None)
    st.session_state.chats[st.session_state.chat_id] = []
    st.session_state.pop("ev_sel", None)
    save_chats()


def remove_doc(doc_id: str) -> None:
    chunks = st.session_state.chunks
    keep = [i for i, c in enumerate(chunks) if c["doc_id"] != doc_id]
    st.session_state.chunks = [chunks[i] for i in keep]
    emb = st.session_state.emb
    st.session_state.emb = emb[keep] if (emb is not None and keep) else None
    st.session_state.docs.pop(doc_id, None)
    st.session_state.lex = None
    if not st.session_state.docs:
        st.session_state.suggestions = []
        st.session_state.index_model = None
    save_store()


def clear_library() -> None:
    st.session_state.docs = {}
    st.session_state.chunks = []
    st.session_state.emb = None
    st.session_state.lex = None
    st.session_state.index_model = None
    st.session_state.suggestions = []
    save_store(force=True)
