"""Recommendation logic for the new app.

Pure functions (no Streamlit calls) so they can be tested directly. Scoring re-uses the original
project's similarity matrices, TF-IDF vectorizers and its helpers `get_top_k_indices` and
`explain_match`. With a single input signal the results are identical to
`recommendation_engine.recommend_by_talk / recommend_by_selected_topics / recommend_by_free_text`
(verified in tests). When several signals are active, their scores are averaged.
Nothing here is cached: every call recomputes from the user's inputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

import original

_engine = original.load("recommendation_engine")  # original engine, loaded by explicit path
from data_access import DataStore


@dataclass
class QuerySpec:
    liked_ids: List[int] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    text: str = ""
    k: int = 6
    approach: str = "transcript_primary"
    text_weight: float = 0.7          # transcript share in free-text search (original engine default)

    def signals(self) -> List[str]:
        s = []
        if self.liked_ids:
            s.append("talks")
        if self.tags:
            s.append("topics")
        if self.text.strip():
            s.append("text")
        return s


@dataclass
class Result:
    table: pd.DataFrame
    notes: List[str]
    spec: QuerySpec
    signals: List[str]


def _talk_scores(store: DataStore, idx: int, approach: str):
    """Score vector for one query talk; mirrors recommendation_engine.recommend_by_talk."""
    S = store.sims
    if approach == "transcript_primary":
        if store.has_t[idx] and np.any(np.delete(S["transcript"][idx], idx) > 0):
            return np.asarray(S["transcript"][idx], dtype=np.float64), False
        return np.asarray(S["tags"][idx], dtype=np.float64), True
    if approach == "combined":
        return np.asarray(S["combined"][idx], dtype=np.float64), False
    if approach == "transcript_only":
        return np.asarray(S["transcript"][idx], dtype=np.float64), False
    if approach == "tags_only":
        return np.asarray(S["tags"][idx], dtype=np.float64), False
    if approach == "popularity":
        v = store.df["views"].to_numpy(dtype=np.float64)
        return v / max(v.max(), 1.0), False
    raise ValueError(f"Unknown approach: {approach}")


def _tag_scores(store: DataStore, tags: List[str]) -> Optional[np.ndarray]:
    if store.vec_g is None or not tags:
        return None
    q = store.vec_g.transform([" | ".join(tags)]).astype(np.float32)
    if q.nnz == 0:
        return None
    return np.clip((q @ store.Xg.T).toarray().ravel(), 0, 1).astype(np.float64)


def _text_scores(store: DataStore, text: str, w: float):
    """Mirrors recommendation_engine.recommend_by_free_text. Returns (scores|None, note)."""
    if store.vec_t is None or store.vec_g is None:
        return None, "The saved TF-IDF vectorizers are not available."
    qt = store.vec_t.transform([text]).astype(np.float32)
    qg = store.vec_g.transform([text]).astype(np.float32)
    ht, hg = qt.nnz > 0, qg.nnz > 0
    if not ht and not hg:
        return None, ("None of the words in your phrase appear in the model vocabulary. "
                      "Try more descriptive, concrete terms.")
    n = len(store.df)
    st_ = np.clip((qt @ store.Xt.T).toarray().ravel(), 0, 1) if ht else np.zeros(n)
    sg_ = np.clip((qg @ store.Xg.T).toarray().ravel(), 0, 1) if hg else np.zeros(n)
    if ht and hg:
        return w * st_ + (1.0 - w) * sg_, ""
    return (st_ if ht else sg_), ""


_FEATURE_NAMES: dict = {}


def _feature_names(vec) -> "np.ndarray":
    """Vocabulary array of a fitted vectorizer, built once. get_feature_names_out() sorts 50k terms on every call,
    which made each recommendation ~15x slower when it was called per result."""
    key = id(vec)
    names = _FEATURE_NAMES.get(key)
    if names is None or _FEATURE_NAMES.get(("vec", key)) is not vec:
        names = vec.get_feature_names_out()
        _FEATURE_NAMES[key] = names
        _FEATURE_NAMES[("vec", key)] = vec
    return names


def shared_terms(store: DataStore, qvec, idx: int, n: int = 5) -> List[str]:
    """Top transcript terms that contribute to cosine(query, talk idx).

    Rows of the TF-IDF matrix are L2-normalised, so cosine = sum over terms of q_t * d_t. The largest
    products are therefore the exact terms that drive the similarity score (nothing is invented).
    """
    if qvec is None or store.Xt is None or store.vec_t is None:
        return []
    try:
        prod = qvec.multiply(store.Xt[idx]).tocoo()
        if prod.nnz == 0:
            return []
        names = _feature_names(store.vec_t)
        order = np.argsort(-prod.data)[: n * 3]
        out: List[str] = []
        for j in order:
            term = str(names[prod.col[j]])
            # skip a bigram whose words are already shown, to avoid near-duplicates
            if any(term != o and (term in o or o in term) for o in out):
                continue
            out.append(term)
            if len(out) >= n:
                break
        return out
    except Exception:
        return []


def _query_vec_transcript(store: DataStore, liked_idx, text: str):
    """Query vector in transcript TF-IDF space: mean of liked-talk rows, plus the phrase if given."""
    from scipy import sparse
    if store.Xt is None:
        return None
    parts = []
    if liked_idx:
        parts.append(sparse.csr_matrix(store.Xt[liked_idx].mean(axis=0)))
    if text.strip() and store.vec_t is not None:
        parts.append(store.vec_t.transform([text]).astype(np.float32))
    if not parts:
        return None
    q = parts[0]
    for extra in parts[1:]:
        q = q + extra
    return q.tocsr()


def recommend(store: DataStore, spec: QuerySpec) -> Result:
    df = store.df
    n = len(df)
    notes: List[str] = []
    vectors, names = [], []
    comp = {}

    liked_idx = [store.id_to_idx[i] for i in spec.liked_ids if i in store.id_to_idx]
    fallback_used = False
    if liked_idx:
        per = []
        for i in liked_idx:
            s, fb = _talk_scores(store, i, spec.approach)
            per.append(s)
            fallback_used |= fb
        vectors.append(np.mean(per, axis=0)); names.append("talks"); comp["talks"] = vectors[-1]
        if fallback_used:
            notes.append("At least one liked talk has no transcript, so tag similarity was used for it.")
    if spec.tags:
        s = _tag_scores(store, spec.tags)
        if s is None:
            notes.append("The selected topics are not in the tag vocabulary.")
        else:
            vectors.append(s); names.append("topics"); comp["topics"] = s
    if spec.text.strip():
        s, note = _text_scores(store, spec.text.strip(), spec.text_weight)
        if s is None:
            notes.append(note)
        else:
            vectors.append(s); names.append("text"); comp["text"] = s

    if not vectors:
        if not notes:
            notes.append("Add at least one liked talk, topic or phrase to get recommendations.")
        return Result(pd.DataFrame(), notes, spec, [])

    mask = np.ones(n, dtype=bool)
    mask[liked_idx] = False
    if len(vectors) == 1:
        scores = vectors[0]                      # identical to the original engine's raw similarity
    else:
        # signals live on different scales (tag cosine >> transcript cosine), so scale each to its own best
        # candidate = 1.0 before averaging; raw per-signal similarities stay available in score_*.
        scaled = [v / v[mask].max() if v[mask].max() > 0 else v for v in vectors]
        scores = np.mean(scaled, axis=0)
    # exclude the user's own liked talks from the candidates
    s_ranked = scores.copy()
    for i in liked_idx:
        s_ranked[i] = -np.inf
    k = max(1, min(spec.k, n - len(liked_idx)))
    # popularity baseline has no per-query similarity: rank by views, ties by row order
    idxs = _engine.get_top_k_indices(s_ranked, k)

    q_tags = set()
    for i in liked_idx:
        q_tags.update(t.lower() for t in df.iloc[i]["tag_list"])
    q_tags.update(t.lower() for t in spec.tags)
    liked_rows = [df.iloc[i] for i in liked_idx]
    qvec = _query_vec_transcript(store, liked_idx, spec.text) if spec.approach != "tags_only" else None

    rows = []
    for rank, idx in enumerate(idxs, 1):
        r = df.iloc[idx]
        shared = [t for t in r["tag_list"] if t.lower() in q_tags]
        rows.append({
            "rank": rank, "idx": int(idx), "talk_id": int(r["talk_id"]), "title": r["title"],
            "speaker": r["speaker_1"], "description": r["description"], "tags": r["tag_list"],
            "shared_tags": shared, "shared_terms": shared_terms(store, qvec, int(idx)), "url": r["url"], "views": int(r["views"]),
            "duration_min": float(r["duration_min"]), "year": int(r["published_year"]),
            "event": r["event"], "score": round(float(scores[idx]), 4),
            "score_talks": round(float(comp["talks"][idx]), 4) if "talks" in comp else None,
            "score_topics": round(float(comp["topics"][idx]), 4) if "topics" in comp else None,
            "score_text": round(float(comp["text"][idx]), 4) if "text" in comp else None,
            "explanation": _explain(spec, names, comp, idx, r, liked_rows, shared, fallback_used),
        })
    return Result(pd.DataFrame(rows), notes, spec, names)


def _explain(spec, names, comp, idx, rec_row, liked_rows, shared, fallback_used) -> str:
    sh = ", ".join(t.title() for t in shared[:3]) if shared else "general thematic overlap"
    if names == ["talks"] and len(liked_rows) == 1:
        # identical wording to the original engine
        return _engine.explain_match(liked_rows[0], rec_row, float(comp["talks"][idx]),
                                     spec.approach, fallback_used)
    parts = []
    if "talks" in comp:
        what = "your liked talk" if len(liked_rows) == 1 else f"your {len(liked_rows)} liked talks"
        parts.append(f"{what} {comp['talks'][idx]:.3f}")
    if "topics" in comp:
        parts.append(f"topics {comp['topics'][idx]:.3f}")
    if "text" in comp:
        parts.append(f"phrase {comp['text'][idx]:.3f}")
    head = "Blend of " if len(parts) > 1 else "Based on "
    return f"{head}{'; '.join(parts)}. Shared themes: {sh}."


def safe_recommend(store: DataStore, spec: QuerySpec) -> Result:
    """Never raises: an unexpected failure becomes an empty result with a visible note."""
    try:
        return recommend(store, spec)
    except Exception as exc:  # defensive: surface as an in-page message instead of a redacted Streamlit error
        return Result(pd.DataFrame(), [f"Recommendations could not be computed ({type(exc).__name__}: {exc})."], spec, [])
