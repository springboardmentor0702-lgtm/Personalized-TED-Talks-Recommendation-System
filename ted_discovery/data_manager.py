"""Data loader and resource manager for TED Talks Recommendation System.
Caches artifacts in memory using Streamlit cache decorators to guarantee sub-millisecond retrieval.
"""
from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "ted_talks_prepared.csv"
M3_DIR = PROJECT_ROOT / "milestone2_outputs"
M5_DIR = PROJECT_ROOT / "module5_outputs"


@st.cache_data(show_spinner=False)
def load_talks_dataset() -> pd.DataFrame:
    """Load the prepared TED talks dataset with formatted metadata columns."""
    df = pd.read_csv(
        DATA_PATH,
        usecols=[
            "talk_id", "title", "speaker_1", "occupations", "views",
            "comments", "duration", "duration_min", "topics", "url",
            "description", "published_year", "event", "transcript"
        ]
    )
    # Clean string fields
    df["title"] = df["title"].fillna("Untitled Talk").astype(str)
    df["speaker_1"] = df["speaker_1"].fillna("TED Speaker").astype(str)
    df["description"] = df["description"].fillna("No description available.").astype(str)
    df["topics"] = df["topics"].fillna("").astype(str)
    df["views"] = pd.to_numeric(df["views"], errors="coerce").fillna(0).astype(int)
    df["comments"] = pd.to_numeric(df["comments"], errors="coerce").fillna(0).astype(int)
    df["duration_min"] = pd.to_numeric(df["duration_min"], errors="coerce").fillna(0.0).round(1)
    df["published_year"] = pd.to_numeric(df["published_year"], errors="coerce").fillna(2000).astype(int)
    df["url"] = df["url"].fillna("https://www.ted.com/talks").astype(str)
    return df


@st.cache_data(show_spinner=False)
def load_talk_index() -> Tuple[pd.DataFrame, Dict[int, int], np.ndarray, np.ndarray]:
    """Load talk_index.csv and build fast index mappings."""
    index_df = pd.read_csv(M3_DIR / "talk_index.csv")
    ids = index_df["talk_id"].to_numpy(dtype=int)
    id_to_idx = {int(tid): i for i, tid in enumerate(ids)}
    has_t = index_df["has_transcript"].to_numpy(dtype=bool)
    has_g = index_df["has_tags"].to_numpy(dtype=bool)
    return index_df, id_to_idx, has_t, has_g


@st.cache_resource(show_spinner=False)
def load_similarity_matrices():
    """Memory-map precomputed similarity matrices from Module 3."""
    S_transcript = np.load(M3_DIR / "similarity_transcript.npy", mmap_mode="r")
    S_tags = np.load(M3_DIR / "similarity_tags.npy", mmap_mode="r")
    S_combined = np.load(M3_DIR / "similarity_combined.npy", mmap_mode="r")
    return {
        "transcript": S_transcript,
        "tags": S_tags,
        "combined": S_combined
    }


@st.cache_resource(show_spinner=False)
def load_vectorizers_and_features():
    """Load TF-IDF vectorizers and sparse matrices for live search queries."""
    vec_t = joblib.load(M3_DIR / "tfidf_transcript_vectorizer.joblib") if (M3_DIR / "tfidf_transcript_vectorizer.joblib").exists() else None
    vec_g = joblib.load(M3_DIR / "tfidf_tags_vectorizer.joblib") if (M3_DIR / "tfidf_tags_vectorizer.joblib").exists() else None
    Xt = sparse.load_npz(M3_DIR / "transcript_tfidf.npz").tocsr()
    Xg = sparse.load_npz(M3_DIR / "tag_tfidf.npz").tocsr()
    return vec_t, vec_g, Xt, Xg


@st.cache_data(show_spinner=False)
def get_all_topics(df: pd.DataFrame) -> List[str]:
    """Extract sorted unique topic tags across all talks."""
    all_tags = set()
    for t_str in df["topics"].dropna():
        tags = [t.strip() for t in t_str.split("|") if t.strip()]
        all_tags.update(tags)
    return sorted(list(all_tags))


@st.cache_data(show_spinner=False)
def load_evaluation_metrics() -> pd.DataFrame:
    """Load Module 5 evaluation results summary."""
    eval_csv = M5_DIR / "evaluation_results.csv"
    if eval_csv.exists():
        return pd.read_csv(eval_csv)
    return pd.DataFrame()


def format_views(num: int) -> str:
    """Format view count into clean editorial notation (e.g., 34.2M views)."""
    if num >= 1_000_000:
        return f"{num / 1_000_000:.1f}M views"
    if num >= 1_000:
        return f"{num / 1_000:.0f}K views"
    return f"{num:,} views"

