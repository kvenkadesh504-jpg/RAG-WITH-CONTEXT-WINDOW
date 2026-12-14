"""Multi-palette gradient design system, HTML/CSS rules, and SVG emblem."""

from __future__ import annotations

import streamlit as st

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
    c1: str = "#6D28D9",
    c2: str = "#7C3AED",
    c3: str = "#EC4899",
    spark: str = "#67E8F9",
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
