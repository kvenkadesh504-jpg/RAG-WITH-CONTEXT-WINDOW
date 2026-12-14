"""Dual LLM backend (Google Gemini + Groq) with token budgeting, reranking, fallback, and streaming."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import textwrap
import time

import streamlit as st

try:
    from groq import Groq
except ImportError:
    Groq = None

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None

from config import (
    BASE_SYSTEM_PROMPT,
    COMPARE_INSTRUCTION,
    GEMINI_MODEL,
    GEMINI_PRESETS,
    MAX_CONTEXT_TOKENS,
    MODEL_PRESETS,
    STYLES,
    TRANSIENT_MARKS,
)


def estimate_tokens(messages) -> int:
    """Rough estimate: about 4 characters per token."""
    return sum(len(m.get("content", "")) for m in messages) // 4


def trim_history(history):
    """Context window management: drop the oldest messages until history fits the budget."""
    trimmed = list(history)
    while estimate_tokens(trimmed) > MAX_CONTEXT_TOKENS and len(trimmed) > 2:
        trimmed.pop(0)
    return trimmed


def wrap(text: str, width: int = 60) -> str:
    return "\n".join(textwrap.fill(line, width) if line.strip() else "" for line in text.splitlines())


def clean_history(history):
    return [{"role": m["role"], "content": m["content"]} for m in history if not m.get("error")]


def clean_key(val: str | None) -> str:
    return str(val or "").strip().strip('"').strip("'")


def detect_provider(api_key: str) -> str:
    key = clean_key(api_key)
    if key.startswith("gsk_"):
        return "groq"
    if key.startswith(("AQ.", "AIza")):
        return "gemini"
    if genai is not None:
        return "gemini"
    return "groq"


def _client_provider(client) -> str:
    if client is None:
        return "groq" if Groq is not None else "gemini"
    if hasattr(client, "chat") and hasattr(client.chat, "completions"):
        return "groq"
    return "gemini"


def _read_secret(*names: str) -> str:
    for name in names:
        try:
            if name in st.secrets:
                val = clean_key(st.secrets[name])
                if val:
                    return val
        except Exception:  # noqa: BLE001
            pass
        val = clean_key(os.environ.get(name))
        if val:
            return val
        try:
            from google.colab import userdata  # type: ignore
            val = clean_key(userdata.get(name))
            if val:
                return val
        except Exception:  # noqa: BLE001
            pass
    return ""


def get_stored_keys() -> dict[str, str]:
    return {
        "gemini": _read_secret("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "groq": _read_secret("GROQ_API_KEY"),
    }


def get_active_credentials(preferred: str = "Auto") -> tuple[str, str, bool]:
    """Return (provider, api_key, from_secrets) prioritizing manual UI input, then secrets."""
    entered = clean_key(st.session_state.get("api_key_input") or st.session_state.get("groq_api_key"))
    if entered:
        return detect_provider(entered), entered, False
    stored = get_stored_keys()
    pref = (preferred or "Auto").lower()
    if pref == "groq" and stored["groq"]:
        return "groq", stored["groq"], True
    if pref == "gemini" and stored["gemini"]:
        return "gemini", stored["gemini"], True
    if stored["gemini"]:
        return "gemini", stored["gemini"], True
    if stored["groq"]:
        return "groq", stored["groq"], True
    return ("gemini" if genai is not None else "groq"), "", False


def get_api_key() -> str:
    return get_active_credentials()[1]


@st.cache_resource(show_spinner=False)
def get_client(api_key: str, provider: str | None = None):
    clean = clean_key(api_key)
    prov = provider or detect_provider(clean)
    if prov == "groq":
        if Groq is None:
            raise RuntimeError("Install groq to use Groq keys: pip install groq")
        return Groq(api_key=clean, timeout=45.0, max_retries=1)
    if genai is None:
        raise RuntimeError("Install google-genai to use Gemini keys: pip install google-genai")
    return genai.Client(api_key=clean)


def is_transient_error(e: Exception) -> bool:
    low = str(e).lower()
    return any(mark.lower() in low for mark in TRANSIENT_MARKS)


def is_missing_model_error(e: Exception) -> bool:
    low = str(e).lower()
    return "404" in low or "model_not_found" in low or "not_found" in low or "does not exist" in low


def is_auth_error(e: Exception) -> bool:
    low = str(e).lower()
    return (
        "api_key_invalid" in low
        or "api key not valid" in low
        or "invalid_api_key" in low
        or "invalid api key" in low
        or "401" in low
        or "unauthorized" in low
        or "permission_denied" in low
    )


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


@st.cache_data(ttl="10m", show_spinner=False)
def _cached_model_list(cache_tag: str, _client) -> list[str]:
    prov = _client_provider(_client)
    found: list[str] = []
    try:
        res = _client.models.list()
        items = getattr(res, "data", res) or []
        for m in items:
            if prov == "gemini":
                actions = getattr(m, "supported_actions", None) or []
                if actions and "generateContent" not in actions:
                    continue
                mid = (getattr(m, "name", "") or "").removeprefix("models/")
                if "gemini" not in mid or any(x in mid for x in ("embedding", "tts", "image", "audio", "robotics")):
                    continue
            else:
                mid = getattr(m, "id", None) or getattr(m, "name", "")
                if not mid or any(x in mid for x in ("whisper", "guard", "tts")):
                    continue
            found.append(mid)
    except Exception:  # noqa: BLE001
        return []
    return found[:8]


def discover_models(client) -> list[str]:
    try:
        prov = _client_provider(client)
        api_key = getattr(client, "api_key", "") or "default"
        key_hash = hashlib.sha1(f"{prov}:{api_key}".encode("utf-8", errors="ignore")).hexdigest()[:12]
        return _cached_model_list(key_hash, client)
    except Exception:  # noqa: BLE001
        return []


def candidate_models(chosen: str, client=None) -> list[str]:
    prov = _client_provider(client)
    presets = GEMINI_PRESETS if prov == "gemini" else MODEL_PRESETS
    models = [chosen] if (chosen and chosen != "Custom") else []
    for preset in presets:
        if preset != "Custom" and preset not in models:
            models.append(preset)
    if client is not None:
        for m in discover_models(client):
            if m not in models:
                models.append(m)
    return models


def helper_models(chosen: str, client=None) -> list[str]:
    prov = _client_provider(client)
    fast = ["gemini-2.5-flash-lite", "gemini-2.0-flash"] if prov == "gemini" else ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"]
    ordered = [m for m in fast if m != chosen]
    for m in candidate_models(chosen, client):
        if m not in ordered:
            ordered.append(m)
    return ordered


def with_retry(fn, tries: int = 3, base_delay: float = 0.8):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1 or not is_transient_error(e):
                raise
            time.sleep(base_delay * (2 ** i) + random.uniform(0.0, 0.3))


def _gemini_contents(messages: list[dict], system_text: str | None = None):
    sys_parts = [system_text] if system_text else []
    contents = []
    for m in messages:
        role = m.get("role", "user")
        txt = m.get("content", "")
        if role == "system":
            if txt:
                sys_parts.append(txt)
            continue
        g_role = "model" if role == "assistant" else "user"
        contents.append(genai_types.Content(role=g_role, parts=[genai_types.Part.from_text(text=txt)]))
    sys_joined = "\n\n".join(p for p in sys_parts if p) or None
    return contents, sys_joined


def groq_complete(client, model: str, messages: list[dict], temperature: float = 0.2, max_tokens: int = 256) -> str:
    if _client_provider(client) == "gemini":
        contents, sys_inst = _gemini_contents(messages)
        cfg = genai_types.GenerateContentConfig(
            system_instruction=sys_inst,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        resp = client.models.generate_content(model=model, contents=contents, config=cfg)
        return resp.text or ""
    r = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_completion_tokens=max_tokens,
    )
    return (r.choices[0].message.content or "") if r.choices else ""


def explain(e: Exception) -> str:
    m = str(e)
    low = m.lower()
    if is_auth_error(e):
        return "API key was rejected. Check your Gemini or Groq API key in Settings and try again."
    if "503" in m or "unavailable" in low or "high demand" in low or "overloaded" in low:
        return "The model is temporarily busy (503). Click Regenerate or pick another model in Settings."
    if "500" in m or "502" in m or "504" in m or "timed out" in low or "timeout" in low:
        return "The request timed out. Please try again in a moment."
    if "429" in m or "rate_limit" in low or "quota" in low or "resource_exhausted" in low:
        return "Rate limit or quota reached. Wait a moment and retry, or switch models in Settings."
    if is_missing_model_error(e):
        return "The selected model was not found. Pick another model in Settings."
    return f"Request failed: {m[:220]}"


def test_connection(api_key: str, model: str, provider: str | None = None) -> tuple[bool, str, list[str]]:
    clean = clean_key(api_key)
    if not clean:
        return False, "Enter a Gemini or Groq API key first.", []
    try:
        prov = provider or detect_provider(clean)
        client = get_client(clean, prov)
        models = discover_models(client)
        chosen = model if (model and model != "Custom") else candidate_models("", client)[0]
        test_list = [chosen] + [m for m in candidate_models("", client) if m != chosen]
        last = None
        for mdl in test_list[:3]:
            try:
                groq_complete(client, mdl, [{"role": "user", "content": "Reply with OK."}], temperature=0, max_tokens=24)
                return True, f"Connected ({mdl})", models
            except Exception as err:  # noqa: BLE001
                if is_auth_error(err):
                    return False, explain(err), []
                last = err
        return False, explain(last or RuntimeError("Connection failed.")), models
    except Exception as err:  # noqa: BLE001
        return False, explain(err), []


def suggest_questions(client, model: str):
    chunks = st.session_state.chunks
    if not chunks:
        return []
    step = max(1, len(chunks) // 8)
    sample = "\n\n".join(c["text"][:500] for c in chunks[::step][:8])
    prompt = (
        "Here are excerpts from a reader's documents. Write three different questions the reader could ask "
        "that these excerpts can answer. Keep each under 12 words. Put one question per line, with no "
        "numbering, bullets or quotation marks.\n\n" + sample
    )
    for m in helper_models(model, client)[:3]:
        try:
            txt = with_retry(
                lambda mdl=m: groq_complete(client, mdl, [{"role": "user", "content": prompt}], temperature=0.4, max_tokens=220),
                tries=2,
                base_delay=0.7,
            )
            txt = strip_think(txt)
            lines = [re.sub(r"^[\s\-\*\d\.\)]+", "", ln).strip().strip('"') for ln in txt.splitlines()]
            parsed = [ln for ln in lines if 8 < len(ln) < 120][:3]
            if parsed:
                return parsed
        except Exception as e:  # noqa: BLE001
            if is_auth_error(e):
                break
            continue
    return []


def condense(client, model: str, history, question: str) -> str:
    hist = trim_history(clean_history(history))
    if not hist:
        return question
    convo = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in hist[-6:])
    prompt = (
        "Rewrite the final question as a standalone search query that makes sense without the "
        "conversation. Return only the query.\n\n"
        f"Conversation:\n{convo}\n\nFinal question: {question}\n\nStandalone query:"
    )
    for m in helper_models(model, client)[:3]:
        try:
            txt = with_retry(
                lambda mdl=m: groq_complete(client, mdl, [{"role": "user", "content": prompt}], temperature=0, max_tokens=160),
                tries=2,
                base_delay=0.7,
            )
            rewritten = strip_think(txt).strip('"')
            if rewritten:
                return rewritten
        except Exception as e:  # noqa: BLE001
            if is_auth_error(e):
                break
            continue
    return question


def rerank_hits(client, model: str, query: str, hits: list[dict], top_k: int) -> list[dict]:
    if len(hits) <= top_k:
        return hits
    chunks = st.session_state.chunks
    passages_txt = "\n\n".join(
        f"[{n}] ({chunks[h['i']]['doc']}): {chunks[h['i']]['text'][:450]}"
        for n, h in enumerate(hits, 1)
    )
    prompt = (
        "Rank the following passage numbers from most relevant to least relevant for answering the question. "
        f"Return ONLY a JSON array of the top {top_k} 1-based integers, e.g. [3, 1, 4].\n\n"
        f"Question: {query}\n\nPassages:\n{passages_txt}"
    )
    for mdl in helper_models(model, client)[:3]:
        try:
            txt = strip_think(groq_complete(client, mdl, [{"role": "user", "content": prompt}], temperature=0, max_tokens=160))
            m = re.search(r"\[[\d,\s]+\]", txt)
            if not m:
                continue
            order = json.loads(m.group(0))
            picked, seen = [], set()
            for idx in order:
                if isinstance(idx, int) and 1 <= idx <= len(hits) and idx not in seen:
                    seen.add(idx)
                    picked.append(hits[idx - 1])
            for j, h in enumerate(hits, 1):
                if len(picked) >= top_k:
                    break
                if j not in seen:
                    picked.append(h)
            if picked:
                return picked[:top_k]
        except Exception as e:  # noqa: BLE001
            if is_auth_error(e):
                break
            continue
    return hits[:top_k]


def generate_followups(client, model: str, question: str, answer: str) -> list[str]:
    if not answer or len(answer) < 20:
        return []
    prompt = (
        "Based on the question and answer below, suggest 2 short follow-up questions the reader "
        "might naturally ask next. Keep each under 9 words. Return one per line, no numbering or quotes.\n\n"
        f"Question: {question}\nAnswer: {answer[:800]}"
    )
    for mdl in helper_models(model, client)[:3]:
        try:
            txt = strip_think(groq_complete(client, mdl, [{"role": "user", "content": prompt}], temperature=0.4, max_tokens=180))
            lines = [re.sub(r"^[\s\-\*\d\.\)]+", "", ln).strip().strip('"') for ln in txt.splitlines()]
            parsed = [ln for ln in lines if 8 < len(ln) < 90][:2]
            if parsed:
                return parsed
        except Exception as e:  # noqa: BLE001
            if is_auth_error(e):
                break
            continue
    return []


def _raw_stream_chunks(client, model: str, system_text: str, messages: list[dict], temperature: float, state: dict):
    if _client_provider(client) == "gemini":
        contents, sys_inst = _gemini_contents(messages, system_text=system_text)
        cfg = genai_types.GenerateContentConfig(system_instruction=sys_inst, temperature=temperature)
        for chunk in client.models.generate_content_stream(model=model, contents=contents, config=cfg):
            um = getattr(chunk, "usage_metadata", None)
            if um and getattr(um, "prompt_token_count", None):
                state["prompt_tokens"] = um.prompt_token_count
            txt = getattr(chunk, "text", None)
            if txt:
                yield txt
        return

    full_messages = [{"role": "system", "content": system_text}, *messages]
    for chunk in client.chat.completions.create(model=model, messages=full_messages, temperature=temperature, stream=True):
        usage = getattr(chunk, "usage", None) or getattr(getattr(chunk, "x_groq", None), "usage", None)
        if usage and getattr(usage, "prompt_tokens", None):
            state["prompt_tokens"] = usage.prompt_tokens
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta


def stream_answer(client, cfg, question: str, passages, history, state: dict, compare_mode: bool = False):
    trimmed = trim_history(clean_history(history))
    if passages:
        ctx = "\n\n".join(
            f"[{n}] ({c['doc']}{', page ' + str(c['page']) if c['page'] else ''})\n{c['text']}"
            for n, c in enumerate(passages, 1)
        )
        system_text = BASE_SYSTEM_PROMPT["content"] + " " + STYLES.get(cfg["style"], STYLES["Balanced"])
        if compare_mode:
            system_text += COMPARE_INSTRUCTION
        user_msg = f"Context passages:\n{ctx}\n\nQuestion: {question}"
        temp = 0.2
    else:
        name = cfg.get("user_name") or "User"
        system_text = (
            f"You are a helpful assistant chatting with {name}. "
            "Give short, clear answers in plain text. No markdown symbols like ** or #. "
            + STYLES.get(cfg["style"], STYLES["Balanced"])
        )
        user_msg = question
        temp = 0.5

    conv_messages = [*trimmed, {"role": "user", "content": user_msg}]
    state["ctx_msgs"] = len(trimmed) + 1
    state["prompt_tokens"] = estimate_tokens([{"role": "system", "content": system_text}, *conv_messages])

    models = candidate_models(cfg["model"], client=client)
    primary_err: Exception | None = None
    last_err: Exception | None = None
    missing_models: set[str] = set()

    for mdl in models:
        for attempt in range(2):
            try:
                it = iter(_raw_stream_chunks(client, mdl, system_text, conv_messages, temp, state))
                first_text = next(it, "")
                if not first_text:
                    last_err = RuntimeError(f"Empty stream returned by {mdl}")
                    continue
                state["model_used"] = mdl
                yield first_text
                for piece in it:
                    yield piece
                return
            except Exception as e:  # noqa: BLE001
                last_err = e
                if mdl == cfg["model"] and primary_err is None:
                    primary_err = e
                if is_auth_error(e):
                    raise
                if is_transient_error(e):
                    if attempt == 0:
                        time.sleep(0.8 + random.uniform(0.0, 0.35))
                        continue
                    break
                if is_missing_model_error(e):
                    missing_models.add(mdl)
                break

    full_messages = [{"role": "system", "content": system_text}, *conv_messages]
    for mdl in [m for m in models if m not in missing_models][:2]:
        try:
            txt = strip_think(groq_complete(client, mdl, full_messages, temperature=temp, max_tokens=1024))
            if txt:
                state["model_used"] = mdl
                yield txt
                return
        except Exception as e:  # noqa: BLE001
            last_err = e
            if is_auth_error(e):
                raise

    err_to_raise = (
        primary_err
        if (primary_err is not None and (last_err is None or is_missing_model_error(last_err)))
        else last_err
    )
    if err_to_raise is not None:
        raise err_to_raise
