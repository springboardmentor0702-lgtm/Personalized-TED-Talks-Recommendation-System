"""Recommendation algorithms and scoring engine for TED Talks Discovery.
Implements the 5 evaluated approaches from Module 5 and multi-tag / free-text semantic query matching.
Strictly authentic scoring with zero fake recommendations.
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import sparse


def get_top_k_indices(scores: np.ndarray, k: int, exclude_idx: Optional[int] = None) -> List[int]:
    """Return top-k indices sorted strictly by descending score, deterministically breaking ties."""
    s = scores.astype(np.float64).copy()
    if exclude_idx is not None and 0 <= exclude_idx < len(s):
        s[exclude_idx] = -np.inf
    k_eff = min(k, len(s) - (1 if exclude_idx is not None else 0))
    if k_eff <= 0:
        return []
    part = np.argpartition(-s, k_eff - 1)[:k_eff]
    ordered = part[np.lexsort((part, -s[part]))]
    return ordered.tolist()


def explain_match(
    query_row: pd.Series,
    rec_row: pd.Series,
    score: float,
    approach: str,
    used_fallback: bool = False
) -> str:
    """Generate authentic, transparent feature attribution explaining why a talk was recommended."""
    if approach == "popularity":
        return f"Global popularity baseline ({rec_row['views']:,} total views)."
    
    q_topics = set(t.strip().lower() for t in str(query_row.get("topics", "")).split("|") if t.strip())
    r_topics = set(t.strip().lower() for t in str(rec_row.get("topics", "")).split("|") if t.strip())
    shared = q_topics.intersection(r_topics)
    shared_str = ", ".join(sorted([t.title() for t in list(shared)[:3]])) if shared else "General thematic overlap"

    if used_fallback:
        return f"Tags fallback applied (missing transcript): matched on {shared_str}."
    
    if approach == "tags_only":
        return f"Curated tag overlap ({shared_str}). Topic cosine similarity: {score:.3f}."
    
    if approach == "transcript_only":
        return f"Spoken transcript semantic similarity ({score:.3f}) with thematic connection to {shared_str}."
    
    if approach == "combined":
        return f"50:50 weighted transcript semantic ({score:.3f}) and topic alignment ({shared_str})."
    
    # transcript_primary
    return f"Primary transcript semantic match ({score:.3f}) reinforced by topics: {shared_str}."


def recommend_by_talk(
    query_idx: int,
    df: pd.DataFrame,
    id_to_idx: Dict[int, int],
    has_t: np.ndarray,
    sim_matrices: Dict[str, np.ndarray],
    approach: str = "transcript_primary",
    k: int = 5
) -> pd.DataFrame:
    """Generate Top-K recommendations for a selected query talk using one of the 5 verified approaches."""
    query_row = df.iloc[query_idx]
    used_fallback = False

    if approach == "transcript_primary":
        S_t = sim_matrices["transcript"]
        S_g = sim_matrices["tags"]
        if has_t[query_idx] and np.any(np.delete(S_t[query_idx], query_idx) > 0):
            scores = S_t[query_idx]
        else:
            scores = S_g[query_idx]
            used_fallback = True
        rec_idxs = get_top_k_indices(scores, k, exclude_idx=query_idx)
    
    elif approach == "combined":
        scores = sim_matrices["combined"][query_idx]
        rec_idxs = get_top_k_indices(scores, k, exclude_idx=query_idx)

    elif approach == "transcript_only":
        scores = sim_matrices["transcript"][query_idx]
        rec_idxs = get_top_k_indices(scores, k, exclude_idx=query_idx)

    elif approach == "tags_only":
        scores = sim_matrices["tags"][query_idx]
        rec_idxs = get_top_k_indices(scores, k, exclude_idx=query_idx)

    elif approach == "popularity":
        views = df["views"].to_numpy()
        order = np.argsort(-views)
        rec_idxs = [idx for idx in order if idx != query_idx][:k]
        scores = np.zeros(len(df))

    else:
        raise ValueError(f"Unknown approach: {approach}")

    # Build results DataFrame
    results = []
    for rank, idx in enumerate(rec_idxs, 1):
        rec_row = df.iloc[idx]
        sim_val = float(scores[idx]) if approach != "popularity" else 0.0
        exp = explain_match(query_row, rec_row, sim_val, approach, used_fallback)
        
        results.append({
            "rank": rank,
            "talk_id": int(rec_row["talk_id"]),
            "title": rec_row["title"],
            "speaker_1": rec_row["speaker_1"],
            "views": int(rec_row["views"]),
            "comments": int(rec_row["comments"]),
            "duration_min": float(rec_row["duration_min"]),
            "published_year": int(rec_row["published_year"]),
            "topics": rec_row["topics"],
            "description": rec_row["description"],
            "url": rec_row["url"],
            "similarity": round(sim_val, 4),
            "explanation": exp,
            "matrix_idx": idx
        })

    return pd.DataFrame(results)


def recommend_by_selected_topics(
    selected_tags: List[str],
    df: pd.DataFrame,
    vec_g,
    Xg: sparse.csr_matrix,
    k: int = 6
) -> pd.DataFrame:
    """Recommend talks matching a multi-tag selection using topic-tag TF-IDF space."""
    if not selected_tags or vec_g is None:
        return pd.DataFrame()
    
    # Query vector in tag TF-IDF space
    tag_query = " | ".join(selected_tags)
    q_vec = vec_g.transform([tag_query]).astype(np.float32)
    if q_vec.nnz == 0:
        return pd.DataFrame()
    
    scores = np.clip((q_vec @ Xg.T).toarray().ravel(), 0, 1)
    rec_idxs = get_top_k_indices(scores, k)

    results = []
    dummy_query = pd.Series({"topics": tag_query})
    for rank, idx in enumerate(rec_idxs, 1):
        rec_row = df.iloc[idx]
        sim_val = float(scores[idx])
        exp = explain_match(dummy_query, rec_row, sim_val, "tags_only")
        
        results.append({
            "rank": rank,
            "talk_id": int(rec_row["talk_id"]),
            "title": rec_row["title"],
            "speaker_1": rec_row["speaker_1"],
            "views": int(rec_row["views"]),
            "comments": int(rec_row["comments"]),
            "duration_min": float(rec_row["duration_min"]),
            "published_year": int(rec_row["published_year"]),
            "topics": rec_row["topics"],
            "description": rec_row["description"],
            "url": rec_row["url"],
            "similarity": round(sim_val, 4),
            "explanation": f"Matched selected topics with {sim_val:.1%} tag overlap.",
            "matrix_idx": idx
        })
    return pd.DataFrame(results)


def recommend_by_free_text(
    query_text: str,
    df: pd.DataFrame,
    vec_t,
    vec_g,
    Xt: sparse.csr_matrix,
    Xg: sparse.csr_matrix,
    k: int = 6,
    transcript_weight: float = 0.7
) -> Tuple[pd.DataFrame, str]:
    """Semantic idea search across spoken transcript and topic-tag vocabulary."""
    if not query_text or not str(query_text).strip():
        return pd.DataFrame(), "Query text is empty."
    
    if vec_t is None or vec_g is None:
        return pd.DataFrame(), "Saved TF-IDF vectorizers are not available."
    
    q_str = str(query_text).strip()
    qt = vec_t.transform([q_str]).astype(np.float32)
    qg = vec_g.transform([q_str]).astype(np.float32)

    has_t_query = (qt.nnz > 0)
    has_g_query = (qg.nnz > 0)

    if not has_t_query and not has_g_query:
        return pd.DataFrame(), "None of the query words appear in the TF-IDF vocabulary. Try using different or more descriptive terms."

    scores_t = np.clip((qt @ Xt.T).toarray().ravel(), 0, 1) if has_t_query else np.zeros(len(df))
    scores_g = np.clip((qg @ Xg.T).toarray().ravel(), 0, 1) if has_g_query else np.zeros(len(df))

    if has_t_query and has_g_query:
        combined_scores = transcript_weight * scores_t + (1.0 - transcript_weight) * scores_g
        source_note = f"Semantic match ({transcript_weight:.0%} transcript + {1.0 - transcript_weight:.0%} topic tags)"
    elif has_t_query:
        combined_scores = scores_t
        source_note = "Spoken transcript semantic match"
    else:
        combined_scores = scores_g
        source_note = "Curated topic-tag match"

    rec_idxs = get_top_k_indices(combined_scores, k)
    
    results = []
    dummy_query = pd.Series({"topics": q_str})
    for rank, idx in enumerate(rec_idxs, 1):
        rec_row = df.iloc[idx]
        sim_val = float(combined_scores[idx])
        
        results.append({
            "rank": rank,
            "talk_id": int(rec_row["talk_id"]),
            "title": rec_row["title"],
            "speaker_1": rec_row["speaker_1"],
            "views": int(rec_row["views"]),
            "comments": int(rec_row["comments"]),
            "duration_min": float(rec_row["duration_min"]),
            "published_year": int(rec_row["published_year"]),
            "topics": rec_row["topics"],
            "description": rec_row["description"],
            "url": rec_row["url"],
            "similarity": round(sim_val, 4),
            "explanation": f"{source_note} (similarity: {sim_val:.3f}).",
            "matrix_idx": idx
        })
    return pd.DataFrame(results), ""

