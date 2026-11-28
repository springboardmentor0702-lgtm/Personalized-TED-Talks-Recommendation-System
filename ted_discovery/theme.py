"""Design tokens and theme management.

The ONLY colours in the interface are the five per theme supplied in light.zip / dark.zip.
Everything else is one of those colours at reduced opacity (rgba), expressed as tokens.
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

import config

DEFAULT_THEME = "light"

PALETTES = {
    "light": {"ink": "#181320", "bg": "#f9f6fe", "primary": "#5a3e89", "secondary": "#86266b", "accent": "#933f65"},
    "dark": {"ink": "#e3deeb", "bg": "#040109", "primary": "#291055", "secondary": "#560b41", "accent": "#681238"},
}


def _rgb(h: str) -> str:
    h = h.lstrip("#")
    return f"{int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}"


def tokens(theme: str) -> dict:
    p = PALETTES[theme]
    ink, bg, pri, sec, acc = (_rgb(p[k]) for k in ("ink", "bg", "primary", "secondary", "accent"))
    t = {
        "--ink": p["ink"], "--bg": p["bg"], "--primary": p["primary"],
        "--secondary": p["secondary"], "--accent": p["accent"],
        "--ink-80": f"rgba({ink}, .82)", "--ink-65": f"rgba({ink}, .68)", "--ink-50": f"rgba({ink}, .52)",
        "--line": f"rgba({ink}, .16)", "--line-strong": f"rgba({ink}, .34)",
        "--wash": f"rgba({ink}, .045)", "--wash-2": f"rgba({ink}, .08)",
        "--tint": f"rgba({pri}, {'.10' if theme == 'light' else '.55'})",
        "--tint-strong": f"rgba({pri}, {'.18' if theme == 'light' else '.85'})",
        "--accent-soft": f"rgba({acc}, {'.14' if theme == 'light' else '.55'})",
        "--secondary-soft": f"rgba({sec}, {'.12' if theme == 'light' else '.5'})",
        "--shadow": f"0 18px 40px -24px rgba({ink}, {'.35' if theme == 'light' else '.0'})",
        "--focus": f"rgba({pri if theme == 'light' else ink}, .95)",
        "--ctl": f"rgba({ink}, .58)",
        # text colour used ON filled primary surfaces
        "--on-primary": p["bg"] if theme == "light" else p["ink"],
        # emphasis colour for text accents (accent is readable on light; ink is the readable one on dark)
        "--emph": p["accent"] if theme == "light" else p["ink"],
        # chart series (best model first, then quieter tints)
        "--c1": p["primary"] if theme == "light" else p["ink"],
        "--c2": f"rgba({ink}, .55)", "--c3": f"rgba({ink}, .38)", "--c4": f"rgba({ink}, .24)", "--c5": f"rgba({ink}, .13)",
        # glass (homepage only). Over the dark footage the text colour is the pale colour of each palette.
        "--glass-ink": p["bg"] if theme == "light" else p["ink"],
        "--glass-ink-rgb": bg if theme == "light" else ink,
        "color-scheme": theme,   # native widgets follow the APP theme, not the operating system
    }
    return t


def initial_theme() -> str:
    """CURIO opens in the LIGHT theme for every visitor, whatever their operating system prefers.
    The in-app toggle changes it for the rest of the session. (The authentication page follows this theme: see pages/login.py and styles/auth_light.css.)"""
    if "theme" not in st.session_state:
        st.session_state["theme"] = DEFAULT_THEME
    return st.session_state["theme"]


def toggle_theme() -> None:
    st.session_state["theme"] = "light" if st.session_state.get("theme") == "dark" else "dark"


def build_css(theme: str) -> str:
    root = ":root{" + ";".join(f"{k}:{v}" for k, v in tokens(theme).items()) + "}"
    fonts = _font_faces()
    css = "".join((config.APP_DIR / "styles" / n).read_text(encoding="utf-8") for n in ("app.css", "curio.css"))
    return f"<style>{fonts}{root}{css}</style>"


def _font_faces() -> str:
    u = f"{config.STATIC_URL}/fonts"
    return f"""
@font-face{{font-family:'Fraunces';src:url({u}/fraunces-latin-wght-normal.woff2) format('woff2');font-weight:100 900;font-style:normal;font-display:swap}}
@font-face{{font-family:'Fraunces';src:url({u}/fraunces-latin-wght-italic.woff2) format('woff2');font-weight:100 900;font-style:italic;font-display:swap}}
@font-face{{font-family:'Plus Jakarta Sans';src:url({u}/plus-jakarta-sans-latin-wght-normal.woff2) format('woff2');font-weight:200 800;font-style:normal;font-display:swap}}
@font-face{{font-family:'IBM Plex Mono';src:url({u}/ibm-plex-mono-latin-400-normal.woff2) format('woff2');font-weight:400;font-style:normal;font-display:swap}}
@font-face{{font-family:'IBM Plex Mono';src:url({u}/ibm-plex-mono-latin-500-normal.woff2) format('woff2');font-weight:500;font-style:normal;font-display:swap}}
"""
