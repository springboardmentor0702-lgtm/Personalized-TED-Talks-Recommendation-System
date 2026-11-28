"""Central configuration for CURIO, a TED Talks discovery app.

The app can live ANYWHERE inside the original project tree (for example
D:\\TED Talks\\ted_discovery_new_app\\ted_discovery). The project root is found by walking up from this
file until a folder containing the original `data_manager.py` and `recommendation_engine.py` is found.
Override with the TED_PROJECT_ROOT environment variable. The current working directory is never used.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Optional

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
STATIC_URL = "/app/static"             # Streamlit static serving (server.enableStaticServing = true)
MIN_STREAMLIT = (1, 46)

ROOT_MARKERS = ("data_manager.py", "recommendation_engine.py")


def _is_root(p: Path) -> bool:
    return all((p / m).is_file() for m in ROOT_MARKERS)


def find_project_root() -> tuple[Optional[Path], List[str]]:
    """Return (root, places_checked)."""
    checked: List[str] = []
    env = os.environ.get("TED_PROJECT_ROOT", "").strip().strip('"')
    if env:
        p = Path(env).expanduser().resolve()
        checked.append(f"TED_PROJECT_ROOT = {p}")
        if _is_root(p):
            return p, checked
    for p in [APP_DIR, *APP_DIR.parents]:
        checked.append(str(p))
        if _is_root(p):
            return p, checked
    return None, checked


_ROOT, ROOT_CHECKED = find_project_root()
PROJECT_ROOT: Path = _ROOT if _ROOT else APP_DIR.parent
ROOT_FOUND = _ROOT is not None

DATA_CSV = PROJECT_ROOT / "ted_talks_prepared.csv"
ARTEFACT_DIR = PROJECT_ROOT / "milestone2_outputs"
EVAL_DIR = PROJECT_ROOT / "module5_outputs"
CLEANING_LOG = PROJECT_ROOT / "cleaning_log.json"

REQUIRED_FILES = {
    "dataset": [DATA_CSV],
    "model artefacts": [ARTEFACT_DIR / n for n in (
        "talk_index.csv", "similarity_transcript.npy", "similarity_tags.npy", "similarity_combined.npy",
        "tfidf_transcript_vectorizer.joblib", "tfidf_tags_vectorizer.joblib", "transcript_tfidf.npz", "tag_tfidf.npz")],
    "evaluation outputs": [EVAL_DIR / n for n in (
        "evaluation_summary.csv", "model_comparison.csv", "collaborative_filtering_feasibility.json", "evaluation_metadata.json")],
}


def check_environment() -> List[str]:
    """Human-readable list of problems; empty means ready."""
    problems: List[str] = []
    try:
        import streamlit
        v = tuple(int(x) for x in streamlit.__version__.split(".")[:2])
        if v < MIN_STREAMLIT:
            problems.append(f"Streamlit {streamlit.__version__} is too old; this app needs {'.'.join(map(str, MIN_STREAMLIT))} or newer "
                            "(pip install --upgrade streamlit).")
    except Exception as exc:  # pragma: no cover
        problems.append(f"Streamlit could not be imported: {exc}")
    for mod in ("numpy", "pandas", "scipy", "sklearn", "joblib"):
        try:
            __import__(mod)
        except Exception as exc:
            problems.append(f"Python package '{mod}' is missing or broken ({exc}). Install with: pip install -r requirements.txt")
    if not ROOT_FOUND:
        problems.append("The original TED Talks project folder was not found. Looked for data_manager.py and "
                        "recommendation_engine.py in: " + "; ".join(ROOT_CHECKED) +
                        ". Set the environment variable TED_PROJECT_ROOT to your project folder (for example D:\\TED Talks).")
        return problems
    REQUIRED_FILES["app assets"] = [STATIC_DIR / "favicon.png"] + [STATIC_DIR / "video" / f"{k}.{e}" for k in VIDEOS for e in ("mp4", "jpg")]
    for group, files in REQUIRED_FILES.items():
        for f in files:
            if not f.is_file():
                problems.append(f"Missing {group} file: {f}")
    return problems


APP_NAME = "CURIO"
APP_TAGLINE = "Follow the question."
ACADEMIC_TITLE = "Personalized TED Talks Recommendation System"
DB_PATH = Path(os.environ.get("CURIO_DB_PATH", str(APP_DIR / "data" / "curio.db")))

# Six supplied videos. tone = brightness of the footage, which decides the text colour laid over it.
VIDEOS = {"doorway": "dark", "cliff": "light", "lotus": "dark", "atrium": "dark", "moss": "light", "islands": "light"}
PAGE_VIDEO = {"home": "doorway", "discover": "cliff", "recommendations": "lotus", "library": "atrium", "insights": "moss",
              "about": "lotus", "help": "islands", "login": "doorway", "profile": "lotus",
              "privacy": "islands", "terms": "islands"}
# lazy mid-page bands (a different clip from the header of the same page)
BAND_VIDEO = {"discover": "islands", "library": "moss", "insights": "cliff", "about": "atrium", "help": "cliff",
              "recommendations": "atrium", "profile": "atrium"}

# (key, script path relative to this entry point, nav label)
PAGES = [
    ("home", "pages/home.py", "Home"),
    ("discover", "pages/discover.py", "Discover"),
    ("recommendations", "pages/recommendations.py", "Recommendations"),
    ("library", "pages/library.py", "Library"),
    ("insights", "pages/insights.py", "Insights"),
    ("about", "pages/about.py", "About"),
    ("help", "pages/help.py", "Help"),
    ("privacy", "pages/privacy.py", "Privacy"),
    ("terms", "pages/terms.py", "Terms"),
    ("login", "pages/login.py", "Log in"),
    ("profile", "pages/profile.py", "Profile"),
]
NAV_KEYS = ["home", "discover", "recommendations", "library", "insights", "about", "help"]

APPROACHES = {
    "transcript_primary": "Transcript-primary, tags as fallback",
    "combined": "Combined TF-IDF (50:50)",
    "transcript_only": "Transcript-only TF-IDF",
    "tags_only": "Tags-only TF-IDF",
    "popularity": "Popularity baseline (views)",
}
# plain-language names for the Advanced settings panel
APPROACH_LABELS = {
    "transcript_primary": "What speakers said, with topics as backup (recommended)",
    "combined": "Equal mix of what was said and topics",
    "transcript_only": "Only what speakers said",
    "tags_only": "Only the topics TED assigned",
    "popularity": "Most watched overall (ignores your picks)",
}
DEFAULT_APPROACH = "transcript_primary"
