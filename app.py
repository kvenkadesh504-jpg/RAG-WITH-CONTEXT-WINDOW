"""DocuMind - Standalone Streamlit RAG & Chat Workspace (Gemini + Groq)."""

from __future__ import annotations

import hashlib
import html
import io
import json
import math
import os
import random
import re
import textwrap
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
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

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    import docx
except ImportError:
    docx = None


# ---------------------------------------------------------------------------
# Config & Constants
# ---------------------------------------------------------------------------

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

QUICK_ACTIONS = {
    "Executive summary": ("Give a crisp executive summary of the indexed documents with key takeaways.", False),
    "Key facts & metrics": ("List the concrete facts, dates, metrics, and technical skills across the documents.", False),
    "Compare documents": ("Compare all indexed documents side by side, highlighting similarities and key differences.", True),
    "Study Q&A": ("Create 5 focused question-and-answer study flashcards grounded in the documents.", False),
}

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


# ---------------------------------------------------------------------------
# Theme & SVG Emblem
# ---------------------------------------------------------------------------

PALETTES = {
    "Quantum Aubergine": {
        "c1": "#3A0F34", "accent": "#5B1B52", "accent2": "#EAAA00", "spark": "#FFD166",
        "Light": {
            "bg": "#DDE3E8", "bg2": "#CFD7DF", "surface": "#FFFFFF", "surface2": "#E8EDF2", "side": "#D4DCE3",
            "ink": "#3A0F34", "muted": "#5A4058", "line": "#C3CCD6",
            "soft": "#F3E8F1", "soft_ink": "#3A0F34",
            "glow": "rgba(234, 170, 0, 0.24)", "glow2": "rgba(91, 27, 82, 0.16)",
            "mark": "#FDE68A", "markink": "#3A0F34",
        },
        "Dark": {
            "bg": "#170916", "bg2": "#250D22", "surface": "#1F101E", "surface2": "#2A1527", "side": "#140813",
            "ink": "#DDE3E8", "muted": "#BFB4C3", "line": "#3E223A",
            "soft": "rgba(234, 170, 0, 0.18)", "soft_ink": "#FCD34D",
            "glow": "rgba(234, 170, 0, 0.18)", "glow2": "rgba(139, 92, 246, 0.18)",
            "mark": "rgba(234, 170, 0, 0.28)", "markink": "#FEF3C7",
        },
    },
    "Montara Midnight": {
        "c1": "#093E78", "accent": "#1258A6", "accent2": "#B8F122", "spark": "#D9FF66",
        "Light": {
            "bg": "#E5EEF9", "bg2": "#D5E4F5", "surface": "#FFFFFF", "surface2": "#ECF2FA", "side": "#DCE8F6",
            "ink": "#0B0B0C", "muted": "#425268", "line": "#C8D7EA",
            "soft": "#DCE9F8", "soft_ink": "#093E78",
            "glow": "rgba(9, 62, 120, 0.18)", "glow2": "rgba(184, 241, 34, 0.22)",
            "mark": "#ECFCCB", "markink": "#0B0B0C",
        },
        "Dark": {
            "bg": "#0B0B0C", "bg2": "#071B34", "surface": "#12151B", "surface2": "#181E28", "side": "#090D14",
            "ink": "#F3F6FA", "muted": "#9BA7B8", "line": "#1E293B",
            "soft": "rgba(9, 62, 120, 0.45)", "soft_ink": "#D9FF66",
            "glow": "rgba(9, 62, 120, 0.44)", "glow2": "rgba(184, 241, 34, 0.18)",
            "mark": "rgba(184, 241, 34, 0.24)", "markink": "#ECFCCB",
        },
    },
    "Aurora Prism": {
        "c1": "#6D28D9", "accent": "#7C3AED", "accent2": "#EC4899", "spark": "#67E8F9",
        "Light": {
            "bg": "#F7F6FC", "surface": "#FFFFFF", "surface2": "#F2EFFB", "side": "#F1EEFA",
            "ink": "#141126", "muted": "#524C6E", "line": "#E4DDF5",
            "soft": "#EDE9FE", "soft_ink": "#5B21B6", "glow": "rgba(124, 58, 237, 0.14)",
            "mark": "#FEF08A", "markink": "#1E1B4B",
        },
        "Dark": {
            "bg": "#0A0B16", "surface": "#121426", "surface2": "#1B1E38", "side": "#0E1020",
            "ink": "#F4F3FF", "muted": "#A39EC9", "line": "#242746",
            "soft": "rgba(139, 92, 246, 0.22)", "soft_ink": "#DDD6FE", "glow": "rgba(236, 72, 153, 0.16)",
            "mark": "rgba(250, 204, 21, 0.25)", "markink": "#FEF9C3",
        },
    },
    "Midnight Neon": {
        "c1": "#3730A3", "accent": "#4F46E5", "accent2": "#06B6D4", "spark": "#A5F3FC",
        "Light": {
            "bg": "#F4F8FF", "surface": "#FFFFFF", "surface2": "#ECF3FE", "side": "#EDF3FC",
            "ink": "#0C1526", "muted": "#475976", "line": "#DCE7F7",
            "soft": "#E0E7FF", "soft_ink": "#3730A3", "glow": "rgba(6, 182, 212, 0.14)",
            "mark": "#BAE6FD", "markink": "#0C4A6E",
        },
        "Dark": {
            "bg": "#070A14", "surface": "#0E1426", "surface2": "#162038", "side": "#0A0F1E",
            "ink": "#EFF6FF", "muted": "#8FA6C9", "line": "#1D2A48",
            "soft": "rgba(79, 70, 229, 0.24)", "soft_ink": "#C7D2FE", "glow": "rgba(6, 182, 212, 0.16)",
            "mark": "rgba(34, 211, 238, 0.24)", "markink": "#CFFAFE",
        },
    },
    "Sunset Coral": {
        "c1": "#BE123C", "accent": "#E11D48", "accent2": "#F97316", "spark": "#FDE68A",
        "Light": {
            "bg": "#FFF8F7", "surface": "#FFFFFF", "surface2": "#FFF0ED", "side": "#FDF1EF",
            "ink": "#1F1218", "muted": "#6B4F58", "line": "#F4DFDC",
            "soft": "#FFE4E6", "soft_ink": "#9F1239", "glow": "rgba(249, 115, 22, 0.14)",
            "mark": "#FED7AA", "markink": "#7C2D12",
        },
        "Dark": {
            "bg": "#120B12", "surface": "#1B121D", "surface2": "#281A2A", "side": "#160D17",
            "ink": "#FFF1F2", "muted": "#C4A3AE", "line": "#352336",
            "soft": "rgba(225, 29, 72, 0.24)", "soft_ink": "#FECDD3", "glow": "rgba(249, 115, 22, 0.16)",
            "mark": "rgba(251, 146, 60, 0.26)", "markink": "#FFEDD5",
        },
    },
    "Ocean Emerald": {
        "c1": "#115E59", "accent": "#0F766E", "accent2": "#0EA5E9", "spark": "#99F6E4",
        "Light": {
            "bg": "#F4FAFA", "surface": "#FFFFFF", "surface2": "#EAF5F4", "side": "#ECF6F5",
            "ink": "#0D1F1E", "muted": "#456360", "line": "#D7E9E7",
            "soft": "#CCFBF1", "soft_ink": "#115E59", "glow": "rgba(14, 165, 233, 0.14)",
            "mark": "#A7F3D0", "markink": "#064E3B",
        },
        "Dark": {
            "bg": "#081214", "surface": "#0F1D21", "surface2": "#162A30", "side": "#0B1619",
            "ink": "#ECFEFF", "muted": "#8CB3B5", "line": "#1D363C",
            "soft": "rgba(15, 118, 110, 0.28)", "soft_ink": "#99F6E4", "glow": "rgba(14, 165, 233, 0.16)",
            "mark": "rgba(45, 212, 191, 0.24)", "markink": "#CCFBF1",
        },
    },
}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, .stApp, button, input, textarea, select {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp, [data-testid="stAppViewContainer"] {
  background:
    radial-gradient(920px 520px at 8% -4%, var(--glow), transparent 62%),
    radial-gradient(780px 460px at 94% 6%, var(--glow2), transparent 60%),
    linear-gradient(180deg, var(--bg) 0%, var(--bg2) 100%) !important;
  color: var(--ink);
}
.stMain, [data-testid="stMain"] { background: transparent !important; }
header[data-testid="stHeader"] { background: transparent !important; }
footer, [data-testid="stDecoration"] { display: none; }
[data-testid="stMainBlockContainer"] { max-width: 1280px; padding-top: 2rem; padding-bottom: 1.5rem; }

[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: 1rem; }

.stApp h1, .stApp h2, .stApp h3 { font-family: 'Inter', sans-serif; color: var(--ink); letter-spacing: -0.02em; font-weight: 700; }
.stApp p, .stApp li, .stApp label, .stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stWidgetLabel"] p { color: var(--ink); }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p { color: var(--muted); }
[data-testid="stMarkdownContainer"] p { line-height: 1.65; }

.dm-head { display: flex; align-items: center; gap: .85rem; }
.dm-head svg { flex: none; filter: drop-shadow(0 4px 12px var(--glow)); }
.dm-title {
  font-size: 1.8rem; font-weight: 700; letter-spacing: -0.03em; margin: 0; line-height: 1.1;
  background: linear-gradient(135deg, var(--ink) 35%, var(--accent2));
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.dm-meta { display: flex; align-items: center; flex-wrap: wrap; gap: .45rem; font-size: .82rem; color: var(--muted); margin: .28rem 0 0 0; }
.dm-chip {
  display: inline-flex; align-items: center; gap: .32rem;
  padding: .12rem .55rem; border-radius: 999px;
  background: var(--soft); color: var(--soft_ink); font-weight: 600; font-size: .74rem;
}
.dm-chip-dot {
  width: 6px; height: 6px; border-radius: 50%;
  background: linear-gradient(135deg, var(--accent), var(--accent2));
}
.dm-rule {
  height: 2px; border-radius: 2px; margin: .85rem 0 1.15rem 0; opacity: .75;
  background: linear-gradient(90deg, var(--accent), var(--accent2), transparent 85%);
}

.dm-swatch-card {
  display: flex; align-items: center; justify-content: space-between; gap: .5rem;
  background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
  padding: .45rem .65rem; margin: .15rem 0 .55rem 0;
}
.dm-swatch-bar {
  height: 10px; flex: 1; border-radius: 999px;
  background: linear-gradient(90deg, var(--c1), var(--accent), var(--accent2), var(--spark));
}
.dm-swatch-dots { display: inline-flex; gap: .25rem; }
.dm-swatch-dots span { width: 12px; height: 12px; border-radius: 50%; border: 1px solid var(--line); }

[data-testid="stChatMessage"] {
  background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
  padding: .95rem 1.1rem; margin-bottom: .75rem;
  box-shadow: 0 2px 10px rgba(0, 0, 0, 0.03);
}
[class*="st-key-q_"] [data-testid="stChatMessage"] { background: var(--surface2); padding: .75rem 1rem; }
[class*="st-key-q_"] [data-testid="stMarkdownContainer"] p { font-weight: 500; margin: 0; }
[class*="st-key-ans_"] [data-testid="stMarkdownContainer"] { max-width: 74ch; }
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: transparent !important; }
[data-testid="stChatInput"] { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; }
[data-testid="stChatInput"] textarea { color: var(--ink); background: transparent; }

a.cite {
  display: inline-flex; align-items: center; justify-content: center;
  min-width: 1.32rem; height: 1.32rem; padding: 0 .34rem; margin: 0 .08rem;
  border-radius: 6px; background: var(--soft); color: var(--soft_ink) !important;
  font-family: 'JetBrains Mono', monospace; font-size: .72rem; font-weight: 600;
  text-decoration: none !important; vertical-align: .12em; line-height: 1;
}
a.cite:hover, a.cite:focus-visible {
  background: linear-gradient(135deg, var(--accent), var(--accent2)); color: var(--onaccent) !important;
}
.caret {
  display: inline-block; width: .48ch; height: 1.05em;
  background: linear-gradient(180deg, var(--accent), var(--accent2));
  vertical-align: -.15em; margin-left: .15rem; border-radius: 2px;
  animation: dm-blink 1s steps(2) infinite;
}
@keyframes dm-blink { 50% { opacity: 0; } }

.src-stripe {
  height: 3px; width: 100%; border-radius: 999px; margin-bottom: .5rem;
  background: linear-gradient(90deg, var(--accent), var(--accent2));
}
.src-head { display: flex; align-items: center; justify-content: space-between; gap: .5rem; }
.src-title { font-size: .86rem; font-weight: 600; color: var(--ink); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.src-num {
  display: inline-flex; align-items: center; justify-content: center;
  min-width: 1.4rem; height: 1.4rem; padding: 0 .32rem; margin-right: .35rem;
  border-radius: 6px; background: var(--soft); color: var(--soft_ink);
  font-family: 'JetBrains Mono', monospace; font-size: .72rem; font-weight: 600;
}
.src-badge {
  flex: none; font-size: .72rem; font-weight: 600; padding: .15rem .55rem; border-radius: 999px;
  background: var(--soft); color: var(--soft_ink); white-space: nowrap;
}
.src-snippet { font-size: .85rem; line-height: 1.58; color: var(--muted); margin-top: .45rem; }
.src-snippet mark { background: var(--mark); color: var(--markink); padding: .04em .18em; border-radius: 3px; }
.ev-anchor { scroll-margin-top: 4.5rem; }

.dm-cap-grid {
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .75rem; margin: .45rem 0 1.05rem 0;
}
.dm-cap-card {
  background: var(--surface); border: 1px solid var(--line); border-radius: 13px; padding: .9rem 1rem;
  border-top: 3px solid var(--accent); transition: border-color .15s, transform .15s;
}
.dm-cap-card:nth-child(2) { border-top-color: var(--accent2); }
.dm-cap-card:nth-child(3) { border-top-color: var(--spark); }
.dm-cap-title { font-size: .86rem; font-weight: 600; color: var(--ink); margin-bottom: .28rem; }
.dm-cap-desc { font-size: .79rem; line-height: 1.5; color: var(--muted); }
.dm-ground {
  display: inline-flex; align-items: center; padding: .12rem .48rem; border-radius: 999px;
  font-size: .69rem; font-weight: 600; background: var(--soft); color: var(--soft_ink);
  border: 1px solid var(--line); white-space: nowrap;
}
.dm-src-top {
  display: flex; align-items: center; justify-content: space-between; gap: .5rem; margin-bottom: .35rem;
}
@media (max-width: 760px) { .dm-cap-grid { grid-template-columns: 1fr; } }

.stButton > button, .stDownloadButton > button, [data-testid="stPopover"] button {
  background: var(--surface); color: var(--ink); border: 1px solid var(--line); border-radius: 10px; font-weight: 500;
  transition: border-color .15s, color .15s, transform .12s;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stPopover"] button:hover {
  border-color: var(--accent); color: var(--accent);
}
.stButton > button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, var(--c1), var(--accent)); color: var(--onaccent); border: none;
}
.stButton > button[data-testid="stBaseButton-primary"]:hover { filter: brightness(1.08); color: var(--onaccent); }
.stButton > button[data-testid="stBaseButton-tertiary"] {
  background: transparent; border-color: transparent; color: var(--muted);
}
.stButton > button[data-testid="stBaseButton-tertiary"]:hover { background: var(--soft); color: var(--accent); }
.stButton > button:disabled { opacity: .48; }

[data-testid="stBaseButton-segmented_control"], button[role="radio"] {
  background: var(--surface) !important; color: var(--muted) !important; border-color: var(--line) !important;
}
[data-testid="stBaseButton-segmented_controlActive"], button[role="radio"][aria-checked="true"] {
  background: var(--soft) !important; color: var(--soft_ink) !important; border-color: var(--accent) !important;
}
[data-testid="stBaseButton-pills"] {
  background: var(--surface) !important; color: var(--ink) !important; border-color: var(--line) !important; border-radius: 999px !important;
}
[data-testid="stBaseButton-pills"]:hover { border-color: var(--accent) !important; color: var(--accent) !important; }

[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="input"] input,
[data-baseweb="textarea"] textarea, [data-baseweb="select"] > div,
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] textarea,
[data-testid="stChatInputTextArea"], [data-testid="stTextInputRootElement"],
[data-testid="stSelectbox"] [role="group"], [data-testid="stMultiSelect"] [role="group"] {
  background: var(--surface) !important; color: var(--ink) !important; border-color: var(--line) !important;
}
[data-testid="stSelectbox"] [role="group"] *, [data-testid="stMultiSelect"] [role="group"] input,
[data-testid="stTextInputRootElement"] input, [data-baseweb="input"] input, [data-baseweb="select"] div {
  color: var(--ink) !important; -webkit-text-fill-color: var(--ink);
}
input::placeholder, textarea::placeholder { color: var(--muted) !important; -webkit-text-fill-color: var(--muted); opacity: 1; }
[data-baseweb="input"] button, [data-baseweb="select"] svg, [data-testid="stExpander"] svg {
  color: var(--muted) !important; fill: currentColor; background: transparent !important;
}
[data-testid="stChatInputSubmitButton"] {
  background: linear-gradient(135deg, var(--c1), var(--accent)) !important; color: var(--onaccent) !important; border-radius: 9px;
}
[data-testid="stChatInputSubmitButton"]:disabled { background: var(--soft) !important; color: var(--muted) !important; }
[data-baseweb="popover"] li, [data-baseweb="popover"] ul, [data-baseweb="menu"],
[data-testid="stPopoverBody"], [data-baseweb="popover"] > div, [data-testid="stTooltipContent"] {
  background: var(--surface) !important; color: var(--ink) !important;
}
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] { background: var(--soft) !important; }
[data-baseweb="tag"] { background: var(--soft) !important; color: var(--soft_ink) !important; }
[data-testid="stFileUploaderDropzone"] { background: var(--surface); border: 1px dashed var(--line); border-radius: 12px; }
[data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] span { color: var(--muted); }
[data-testid="stFileUploaderDropzone"] button { background: var(--surface2) !important; color: var(--ink) !important; border: 1px solid var(--line) !important; }
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; background: var(--surface); }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p { color: var(--ink); font-weight: 500; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--line) !important; border-radius: 12px; background: var(--surface); }

:focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
"""


def documind_svg(
    size: int = 38,
    uid: str = "app",
    c1: str = "#3A0F34",
    c2: str = "#5B1B52",
    c3: str = "#EAAA00",
    spark: str = "#FFD166",
) -> str:
    """Return a palette-matched geometric DocuMind vector emblem."""
    g1, g2 = f"dmG-{uid}", f"dmS-{uid}"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" width="{size}" height="{size}" fill="none" aria-hidden="true">'
        f'<defs>'
        f'<linearGradient id="{g1}" x1="4" y1="2" x2="36" y2="38" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="{c1}"/><stop offset="52%" stop-color="{c2}"/><stop offset="100%" stop-color="{c3}"/>'
        f'</linearGradient>'
        f'<linearGradient id="{g2}" x1="25" y1="6" x2="34" y2="15" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="{spark}"/><stop offset="100%" stop-color="#FFFFFF"/>'
        f'</linearGradient>'
        f'</defs>'
        f'<rect x="1" y="1" width="38" height="38" rx="10" fill="url(#{g1})"/>'
        f'<rect x="1.5" y="1.5" width="37" height="37" rx="9.5" stroke="#FFFFFF" stroke-opacity="0.25"/>'
        f'<path d="M11.5 9.5C11.5 8.67 12.17 8 13 8H22.2L28.5 14.3V29.5C28.5 30.33 27.83 31 27 31H13C12.17 31 11.5 30.33 11.5 29.5V9.5Z" fill="#FFFFFF" fill-opacity="0.16" stroke="#FFFFFF" stroke-width="1.6" stroke-linejoin="round"/>'
        f'<path d="M22 8V13.2C22 13.97 22.63 14.6 23.4 14.6H28.5" stroke="#FFFFFF" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        f'<rect x="14.8" y="17.5" width="10.4" height="2.2" rx="1.1" fill="{spark}"/>'
        f'<rect x="14.8" y="21.5" width="8.6" height="2" rx="1" fill="#FFFFFF" fill-opacity="0.92"/>'
        f'<rect x="14.8" y="25.2" width="6.2" height="2" rx="1" fill="#FFFFFF" fill-opacity="0.68"/>'
        f'<path d="M29.5 6.5L30.5 9.5L33.5 10.5L30.5 11.5L29.5 14.5L28.5 11.5L25.5 10.5L28.5 9.5L29.5 6.5Z" fill="url(#{g2})"/>'
        f'</svg>'
    )


def resolve_theme(palette_name: str, mode: str) -> dict:
    p = PALETTES.get(palette_name, PALETTES["Quantum Aubergine"])
    m = p.get(mode, p["Light"])
    return {
        "bg2": m.get("surface2", m["bg"]),
        "glow2": m.get("glow", "transparent"),
        **m,
        "c1": p["c1"],
        "accent": p["accent"],
        "accent2": p["accent2"],
        "spark": p["spark"],
        "onaccent": "#FFFFFF",
    }


def apply_streamlit_theme() -> None:
    t = resolve_theme(st.session_state.get("palette") or "Quantum Aubergine", st.session_state.get("theme") or "Light")
    try:
        if st._config.get_option("theme.primaryColor") != t["accent"]:
            st._config.set_option("theme.primaryColor", t["accent"])
            st.rerun()
    except st.errors.StreamlitAPIException:
        pass
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "RerunException":
            raise


def inject_css(palette_name: str, theme_name: str) -> None:
    t = resolve_theme(palette_name, theme_name)
    scheme = "dark" if theme_name == "Dark" else "light"
    variables = ":root{color-scheme:" + scheme + ";" + "".join(f"--{k}:{v};" for k, v in t.items()) + "}"
    st.html(f"<style>{variables}{CSS}</style>")


# ---------------------------------------------------------------------------
# Session State & Disk Persistence
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Dual LLM Backend (Google Gemini + Groq)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# RAG Ingestion, Embeddings, BM25, Hybrid Retrieval & Groundedness
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# UI Components & Chat Turn Runner
# ---------------------------------------------------------------------------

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


def render_capabilities() -> None:
    st.markdown(
        '<div class="dm-cap-grid">'
        '<div class="dm-cap-card">'
        '<div class="dm-cap-title">Attach directly in chat</div>'
        '<div class="dm-cap-desc">Drop PDF, DOCX, TXT, or Markdown files in the message bar to index and analyze right away.</div>'
        '</div>'
        '<div class="dm-cap-card">'
        '<div class="dm-cap-title">Hybrid search &amp; rerank</div>'
        '<div class="dm-cap-desc">Combines local semantic embeddings, BM25 keyword matching, MMR diversity, and LLM reranking.</div>'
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


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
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


if __name__ == "__main__":
    main()
