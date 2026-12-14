"""Document extraction, chunking, local embeddings, BM25, hybrid retrieval, and compare mode."""

from __future__ import annotations

import hashlib
import io
import math
import re
from collections import Counter

import numpy as np
import streamlit as st

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None
try:
    import docx
except ImportError:
    docx = None

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COMPARE_RE,
    LOCAL_EMBED_MODEL,
    MIN_SCORE,
    MMR_LAMBDA,
    OVERVIEW_RE,
    RRF_K,
    STOPWORDS,
    TOKEN_RE,
    TOP_K,
)
from llm import rerank_hits, suggest_questions
from state import save_store


@st.cache_resource(show_spinner="Loading local embedding model...")
def get_embedder():
    try:
        from sentence_transformers import SentenceTransformer
        try:
            return SentenceTransformer(LOCAL_EMBED_MODEL, local_files_only=True)
        except Exception:  # noqa: BLE001
            return SentenceTransformer(LOCAL_EMBED_MODEL)
    except Exception:  # noqa: BLE001 - falls back seamlessly to BM25
        return None


def embed_local(texts: list[str]) -> np.ndarray | None:
    embedder = get_embedder()
    if embedder is None:
        return None
    arr = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(arr, dtype=np.float32)


def clean_extracted_text(text: str) -> str:
    return re.sub(r"-\s*\n\s*([a-zA-Z])", r"\1", text)


def extract_pages(name: str, data: bytes):
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        if PdfReader is None:
            raise RuntimeError("PDF support requires pypdf.")
        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, clean_extracted_text(p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    if ext == "docx":
        if docx is None:
            raise RuntimeError("DOCX support requires python-docx.")
        d = docx.Document(io.BytesIO(data))
        return [(None, "\n\n".join(p.text for p in d.paragraphs if p.text.strip()))]
    return [(None, data.decode("utf-8", errors="ignore"))]


def _units(text: str, size: int):
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            yield para
            continue
        for sent in re.split(r"(?<=[.!?])\s+", para):
            while len(sent) > size:
                yield sent[:size]
                sent = sent[size:]
            if sent.strip():
                yield sent.strip()


def split_text(text: str, size: int, overlap: int):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks, cur = [], ""
    for unit in _units(text, size):
        if cur and len(cur) + len(unit) + 2 > size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            if " " in tail:
                tail = tail[tail.find(" ") + 1:]
            cur = (tail + " " + unit).strip()
        else:
            cur = f"{cur}\n\n{unit}" if cur else unit
    if cur.strip():
        chunks.append(cur)
    return chunks


def ingest(client, files, cfg) -> None:
    added = 0
    with st.status("Indexing documents", expanded=True) as status:
        for f in files:
            data = f.getvalue()
            doc_id = hashlib.sha1(data).hexdigest()[:12]
            if doc_id in st.session_state.docs:
                st.write(f"{f.name} is already indexed.")
                continue
            try:
                pages = extract_pages(f.name, data)
            except Exception as e:  # noqa: BLE001
                st.write(f"{f.name} could not be read: {e}")
                continue
            new = [
                {"doc_id": doc_id, "doc": f.name, "page": page, "text": t}
                for page, text in pages
                for t in split_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
            ]
            if not new:
                st.write(f"{f.name} has no extractable text.")
                continue
            st.write(f"Embedding {len(new)} passages from {f.name}")
            vecs = embed_local([c["text"] for c in new])
            if vecs is None:
                dim = st.session_state.emb.shape[1] if st.session_state.emb is not None else 384
                vecs = np.zeros((len(new), dim), dtype=np.float32)
            emb = st.session_state.emb
            if emb is not None and emb.shape[1] != vecs.shape[1]:
                re_vecs = embed_local([c["text"] for c in st.session_state.chunks])
                if re_vecs is not None and re_vecs.shape[1] == vecs.shape[1]:
                    emb = re_vecs
                else:
                    vecs = np.zeros((len(new), emb.shape[1]), dtype=np.float32)
            st.session_state.emb = vecs if emb is None else np.vstack([emb, vecs])
            st.session_state.chunks.extend(new)
            st.session_state.docs[doc_id] = {"name": f.name, "pages": len(pages), "passages": len(new)}
            added += 1
        if added:
            st.session_state.index_model = LOCAL_EMBED_MODEL
            st.session_state.lex = None
            st.session_state.suggestions = suggest_questions(client, cfg["model"]) if client is not None else []
            save_store()
            status.update(label=f"Added {added} {'document' if added == 1 else 'documents'}", state="complete", expanded=False)
        else:
            status.update(label="Nothing new added", state="complete", expanded=False)
    st.session_state.uploader_key += 1


def tokenize(text: str):
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def lexical_index() -> dict:
    chunks = st.session_state.chunks
    lex = st.session_state.lex
    if lex is None or lex["n"] != len(chunks):
        tfs = [Counter(tokenize(c["text"])) for c in chunks]
        df = Counter()
        for tf in tfs:
            df.update(tf.keys())
        lens = np.array([sum(tf.values()) for tf in tfs], dtype=np.float32)
        lex = {
            "n": len(chunks),
            "tfs": tfs,
            "df": df,
            "lens": lens,
            "avg": float(max(lens.mean(), 1.0)) if len(lens) else 1.0,
        }
        st.session_state.lex = lex
    return lex


def bm25(query_tokens, idxs, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    lex = lexical_index()
    n = lex["n"]
    scores = np.zeros(len(idxs), dtype=np.float32)
    for t in set(query_tokens):
        df = lex["df"].get(t, 0)
        if not df:
            continue
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for j, i in enumerate(idxs):
            f = lex["tfs"][i].get(t)
            if f:
                norm = k1 * (1 - b + b * lex["lens"][i] / lex["avg"])
                scores[j] += idf * f * (k1 + 1) / (f + norm)
    return scores


def is_overview(question: str) -> bool:
    return bool(OVERVIEW_RE.search(question))


def target_docs_for_query(question: str, scope) -> set[str] | None:
    q_tokens = set(TOKEN_RE.findall(question.lower()))
    if not q_tokens:
        return scope
    matched = set()
    generic = {"pdf", "docx", "txt", "md", "doc", "docs", "file", "resume", "cv", "report", "paper", "2024", "2025", "2026"}
    for doc_id, info in st.session_state.docs.items():
        if scope and doc_id not in scope:
            continue
        name_tokens = {t for t in TOKEN_RE.findall(info["name"].lower()) if len(t) >= 3 and t not in generic}
        if name_tokens & q_tokens:
            matched.add(doc_id)
    return matched or scope


def is_compare(question: str, scope) -> bool:
    docs_in_scope = {d for d in st.session_state.docs if not scope or d in scope}
    if len(docs_in_scope) < 2:
        return False
    if COMPARE_RE.search(question):
        return True
    targeted = target_docs_for_query(question, scope)
    return targeted is not None and len(targeted) >= 2 and targeted != scope


def overview_hits(cfg, k: int | None = None, question: str = ""):
    chunks = st.session_state.chunks
    scope = target_docs_for_query(question, cfg["scope"]) if question else cfg["scope"]
    by_doc: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        if not scope or c["doc_id"] in scope:
            by_doc.setdefault(c["doc_id"], []).append(i)
    if not by_doc:
        return []
    k = k or max(TOP_K, 8)
    per_doc = max(2, k // len(by_doc))
    hits = []
    for ids in by_doc.values():
        if len(ids) <= per_doc:
            picked = ids
        else:
            picked = sorted({ids[round(x)] for x in np.linspace(0, len(ids) - 1, per_doc)})
        hits.extend({"i": i, "score": 0.0, "match": ["overview"]} for i in picked)
    return hits[: max(k, len(by_doc) * 2)]


def score_subset(query: str, idxs: np.ndarray, top_k: int, qv=None):
    if idxs.size == 0:
        return [], qv
    emb = st.session_state.emb[idxs]
    cos = np.zeros(len(idxs), dtype=np.float32)
    dense_ok = False
    if bool(np.any(emb)):
        try:
            if qv is None:
                q_arr = embed_local([query])
                qv = q_arr[0] if q_arr is not None else None
            if qv is not None and qv.shape[0] == emb.shape[1]:
                cos = emb @ qv
                dense_ok = True
        except Exception:  # noqa: BLE001
            dense_ok = False

    pool = min(len(idxs), max(top_k * 4, 20))
    fused: dict[int, float] = {}
    if dense_ok:
        for r, j in enumerate(np.argsort(-cos)[:pool]):
            fused[int(j)] = fused.get(int(j), 0.0) + 1.0 / (RRF_K + r + 1)

    lex_scores = bm25(tokenize(query), idxs.tolist())
    lex_order = [int(j) for j in np.argsort(-lex_scores)[:pool] if lex_scores[j] > 0]
    for r, j in enumerate(lex_order):
        fused[j] = fused.get(j, 0.0) + 1.0 / (RRF_K + r + 1)

    cands = [
        j for j in sorted(fused, key=fused.get, reverse=True)
        if (dense_ok and cos[j] >= MIN_SCORE) or lex_scores[j] > 0
    ]
    if not cands:
        return [], qv

    if dense_ok and len(cands) > top_k:
        rel = np.array([fused[j] for j in cands], dtype=np.float32)
        rel /= rel.max()
        vecs = emb[cands]
        chosen, rest = [0], list(range(1, len(cands)))
        while rest and len(chosen) < top_k:
            redundancy = (vecs[rest] @ vecs[chosen].T).max(axis=1)
            score = MMR_LAMBDA * rel[rest] - (1 - MMR_LAMBDA) * redundancy
            pick = rest[int(np.argmax(score))]
            chosen.append(pick)
            rest.remove(pick)
        picked = [cands[c] for c in chosen]
    else:
        picked = cands[:top_k]

    hits = []
    for j in picked:
        match = []
        if dense_ok and cos[j] >= MIN_SCORE:
            match.append("meaning")
        if lex_scores[j] > 0:
            match.append("keywords")
        score = float(cos[j]) if dense_ok else float(min(1.0, lex_scores[j] / max(float(lex_scores.max()), 1.0)))
        hits.append({"i": int(idxs[j]), "score": score, "match": match})
    return hits, qv


def compare_hits(cfg, query: str, raw_prompt: str = ""):
    chunks = st.session_state.chunks
    scope = target_docs_for_query(f"{raw_prompt} {query}", cfg["scope"])
    doc_ids = [d for d in st.session_state.docs if not scope or d in scope]
    if len(doc_ids) < 2:
        doc_ids = [d for d in st.session_state.docs if not cfg["scope"] or d in cfg["scope"]]
    if not doc_ids:
        return []
    per_doc = max(2, min(4, 8 // len(doc_ids)))
    qv = None
    all_hits = []
    for d in doc_ids:
        idxs = np.array([i for i, c in enumerate(chunks) if c["doc_id"] == d], dtype=int)
        doc_hits, qv = score_subset(query, idxs, per_doc, qv=qv)
        if not doc_hits and idxs.size > 0:
            doc_hits = [{"i": int(i), "score": 0.0, "match": ["overview"]} for i in idxs[:per_doc]]
        all_hits.extend(doc_hits)
    return all_hits


def compute_grounding(answer: str, passages: list[dict]) -> int:
    """Estimate percentage of non-stopword answer terms supported by retrieved passages."""
    if not answer or not passages:
        return 0
    cleaned = re.sub(r"\[[^\]]+\]", " ", answer)
    ans_tokens = tokenize(cleaned)
    if not ans_tokens:
        return 0
    src_tokens = {tok for p in passages for tok in tokenize(p.get("text", ""))}
    if not src_tokens:
        return 0
    src_prefixes = {s[:5] for s in src_tokens if len(s) >= 5}
    supported = sum(
        1 for tok in ans_tokens
        if tok in src_tokens or (len(tok) >= 5 and tok[:5] in src_prefixes)
    )
    return max(0, min(100, int(round(100 * supported / len(ans_tokens)))))


def retrieve(client, cfg, query: str, raw_prompt: str = ""):
    chunks = st.session_state.chunks
    scope = target_docs_for_query(f"{raw_prompt} {query}", cfg["scope"])
    idxs = np.array([i for i, c in enumerate(chunks) if not scope or c["doc_id"] in scope], dtype=int)
    cands, _ = score_subset(query, idxs, max(TOP_K * 2, 10))
    if not cands and scope != cfg["scope"]:
        idxs = np.array([i for i, c in enumerate(chunks) if not cfg["scope"] or c["doc_id"] in cfg["scope"]], dtype=int)
        cands, _ = score_subset(query, idxs, max(TOP_K * 2, 10))
    if raw_prompt and raw_prompt.strip().lower() != query.strip().lower() and idxs.size > 0:
        raw_hits, _ = score_subset(raw_prompt, idxs, TOP_K)
        seen = {h["i"] for h in cands}
        for h in raw_hits:
            if h["i"] not in seen:
                cands.append(h)
                seen.add(h["i"])
    if not cands:
        return []
    return rerank_hits(client, cfg["model"], query, cands, TOP_K)
