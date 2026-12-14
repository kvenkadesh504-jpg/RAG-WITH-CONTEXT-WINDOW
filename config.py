"""Configuration constants, model presets, prompts, and regex patterns for DocuMind."""

from __future__ import annotations

import re
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent / ".folio_store"

MODEL = "openai/gpt-oss-120b"  # change if Groq retires it
MODEL_PRESETS = [
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
    "qwen/qwen3-32b",
    "Custom",
]
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_PRESETS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.5-pro",
    "Custom",
]

LOCAL_EMBED_MODEL = "all-MiniLM-L6-v2"
MAX_CONTEXT_TOKENS = 3000  # budget for remembered history
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 5
MIN_SCORE = 0.25
RRF_K = 60
MMR_LAMBDA = 0.7

BASE_SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "You are a helpful document assistant. Answer using only the numbered context passages provided "
        "and cite them inline like [1] or [2]. Give short, clear answers in plain text. "
        "No markdown symbols like ** or #. If the passages do not contain the answer, say so plainly."
    ),
}

COMPARE_INSTRUCTION = (
    " Because this question compares multiple documents, organize the key findings in a clean comparison "
    "table followed by concise takeaways, citing every fact inline."
)

STYLES = {
    "Brief": "Keep the answer to two to four short sentences in plain text.",
    "Balanced": "Give a clear, concise answer in plain text paragraphs.",
    "Detailed": "Provide a thorough, well-organized answer covering every relevant detail from the passages.",
}

DEFAULT_SUGGESTIONS = [
    "Summarize the main points",
    "List the key terms and definitions",
    "Compare the indexed documents",
]

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be been by can could did do does for from had has have how i if in into is it "
    "its me my no not of on or our so such than that the their them then there these they this those to "
    "was we were what when where which who whom why will with would you your about tell explain give list "
    "describe please".split()
)
CITE_RE = re.compile(r"\[(\d{1,2}(?:\s*[,;]\s*\d{1,2})*)\]")

OVERVIEW_RE = re.compile(
    r"\b(summar\w*|overview|outline|gist|tl;?dr|main (points|ideas|topics)|key points|"
    r"(about|describe|explain) (this|the|my|all)?\s*(pdf|doc\w*|file|paper|report|resume|book)|"
    r"what (is|'s) (this|the) (pdf|doc\w*|file|paper|report|resume|book)( about)?)\b",
    re.IGNORECASE,
)

COMPARE_RE = re.compile(
    r"\b(compar\w*|versus|vs\.?|differen\w*|contrast|better|between|both|side by side|rank|who has)\b",
    re.IGNORECASE,
)

TRANSIENT_MARKS = (
    "429", "500", "502", "503", "504",
    "rate_limit", "service_unavailable", "unavailable", "internal",
    "high demand", "overloaded", "timed out", "timeout", "try again",
)
