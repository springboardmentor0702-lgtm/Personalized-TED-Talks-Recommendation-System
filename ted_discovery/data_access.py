"""Data access: one cached DataStore built from the original project's assets."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
import streamlit as st

import config

import original

original.ensure_project_on_path()
_dm = original.load("data_manager")  # original loader, reused for index, matrices and vectorizers


class BackendError(RuntimeError):
    """A data or model asset is missing, corrupt or inconsistent. The message is safe to show to the user."""

COLUMNS = ["talk_id", "title", "speaker_1", "occupations", "views", "comments", "duration_min", "topics",
           "url", "description", "published_year", "event"]


@dataclass
class DataStore:
    df: pd.DataFrame                 # row i == matrix row i of every similarity matrix
    id_to_idx: Dict[int, int]
    has_t: np.ndarray
    sims: Dict[str, np.ndarray]
    vec_t: object
    vec_g: object
    Xt: object
    Xg: object
    topics: List[str]                # sorted unique tags
    topic_counts: pd.Series


def _load_df() -> pd.DataFrame:
    try:
        df = pd.read_csv(config.DATA_CSV, usecols=COLUMNS)
    except FileNotFoundError as exc:
        raise BackendError(f"Dataset not found: {config.DATA_CSV}") from exc
    except ValueError as exc:
        raise BackendError(f"Dataset {config.DATA_CSV.name} does not have the expected columns: {exc}") from exc
    for c in ("title", "speaker_1", "description", "topics", "url", "event", "occupations"):
        df[c] = df[c].fillna("").astype(str)
    df["views"] = pd.to_numeric(df["views"], errors="coerce").fillna(0).astype(int)
    df["comments"] = pd.to_numeric(df["comments"], errors="coerce").fillna(0).astype(int)
    df["duration_min"] = pd.to_numeric(df["duration_min"], errors="coerce").fillna(0.0).round(1)
    df["published_year"] = pd.to_numeric(df["published_year"], errors="coerce").fillna(0).astype(int)
    df["tag_list"] = df["topics"].map(lambda s: [t.strip() for t in s.split("|") if t.strip()])
    return df


@st.cache_resource(show_spinner=False)
def get_store() -> DataStore:
    df = _load_df()
    try:
        index_df, id_to_idx, has_t, _ = _dm.load_talk_index()
        # Guard: matrix rows are addressed by talk_index order. Re-align if the CSV order ever differs.
        if not np.array_equal(df["talk_id"].to_numpy(), index_df["talk_id"].to_numpy()):
            if set(df["talk_id"]) != set(index_df["talk_id"]):
                raise BackendError("talk_index.csv and the dataset contain different talk IDs.")
            df = df.set_index("talk_id").loc[index_df["talk_id"]].reset_index()
        sims = _dm.load_similarity_matrices()
        vec_t, vec_g, Xt, Xg = _dm.load_vectorizers_and_features()
    except BackendError:
        raise
    except FileNotFoundError as exc:
        raise BackendError(f"A model artefact is missing: {exc.filename or exc}") from exc
    except Exception as exc:  # corrupt pickle, incompatible scikit-learn/numpy version, bad shape
        raise BackendError(f"A model artefact could not be loaded ({type(exc).__name__}: {exc}). "
                           "If the files were created with a different scikit-learn or NumPy version, "
                           "re-run Module 3 to regenerate them in this environment.") from exc
    n = len(df)
    for k, m in sims.items():
        if m.shape != (n, n):
            raise BackendError(f"Similarity matrix '{k}' has shape {m.shape}, expected {(n, n)} for {n} talks.")
    if Xt.shape[0] != n or Xg.shape[0] != n:
        raise BackendError("TF-IDF matrices do not have one row per talk.")
    counts = pd.Series([t for tl in df["tag_list"] for t in tl]).value_counts()
    return DataStore(df, id_to_idx, has_t, sims, vec_t, vec_g, Xt, Xg,
                     sorted(counts.index.tolist()), counts)


@st.cache_data(show_spinner=False)
def get_eval() -> Dict[str, object]:
    try:
        summary = pd.read_csv(config.EVAL_DIR / "evaluation_summary.csv")
        comparison = pd.read_csv(config.EVAL_DIR / "model_comparison.csv")
        with open(config.EVAL_DIR / "collaborative_filtering_feasibility.json", encoding="utf-8") as fh:
            cf = json.load(fh)
        with open(config.EVAL_DIR / "evaluation_metadata.json", encoding="utf-8") as fh:
            meta = json.load(fh)
    except (FileNotFoundError, ValueError) as exc:
        raise BackendError(f"Module 5 evaluation outputs could not be read from {config.EVAL_DIR}: {exc}") from exc
    return {"summary": summary, "comparison": comparison, "cf": cf, "meta": meta}


def format_views(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return f"{n:,}"


def talk_label(row: pd.Series) -> str:
    return f"{row['title']} by {row['speaker_1']}"


@st.cache_data(show_spinner=False)
def talk_count() -> int:
    return int(len(pd.read_csv(config.ARTEFACT_DIR / "talk_index.csv", usecols=["talk_id"])))


@st.cache_data(show_spinner=False)
def cleaning_summary() -> dict:
    """Optional: the cleaning log from the data-preparation step. Returns {} when it is not in the project."""
    for p in (config.CLEANING_LOG, config.PROJECT_ROOT / "outputs" / "cleaning_log.json"):
        if p.is_file():
            with open(p, encoding="utf-8") as fh:
                return json.load(fh)
    return {}
