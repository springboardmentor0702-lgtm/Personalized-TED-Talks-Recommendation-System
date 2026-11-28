"""CURIO entry point.

Launch from anywhere:   streamlit run "D:\\TED Talks\\ted_discovery_new_app\\ted_discovery\\app.py"
The original project folder is located automatically (see config.py); the working directory does not matter.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import streamlit as st

import config

_icon = config.STATIC_DIR / "favicon.png"
st.set_page_config(page_icon=str(_icon) if _icon.is_file() else None, layout="wide", initial_sidebar_state="collapsed",
                   menu_items={"About": "CURIO: a content-based TED Talks discovery engine (TF-IDF over transcripts and topic tags)."})

problems = config.check_environment()
if problems:
    import components
    components.diagnostics(problems)
    st.stop()

TITLES = {"home": "CURIO \u00b7 Follow the question", "discover": "Discover \u00b7 CURIO", "recommendations": "Your recommendations \u00b7 CURIO",
          "library": "Talks library \u00b7 CURIO", "insights": "Model insights \u00b7 CURIO", "about": "About \u00b7 CURIO",
          "help": "Help and FAQ \u00b7 CURIO", "privacy": "Privacy \u00b7 CURIO", "terms": "Terms of use \u00b7 CURIO", "login": "Log in \u00b7 CURIO", "profile": "Your profile \u00b7 CURIO"}

pages = [st.Page(path, title=TITLES[key], url_path="" if key == "home" else key, default=(key == "home"))
         for key, path, _label in config.PAGES]
st.navigation(pages, position="hidden").run()
