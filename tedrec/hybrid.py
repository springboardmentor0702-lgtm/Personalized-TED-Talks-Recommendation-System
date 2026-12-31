"""Module 4c: Recommendation Scores and Ranked Recommendations.

Content-based and collaborative scores live on different scales, so each is stretched
to 0..1 per user and then blended:  final = alpha * collaborative + (1 - alpha) * content

`Recommender.recommend` can also run either engine alone (engine="content" or
engine="collaborative"), so the three approaches can be compared and tested separately.
"""

import json
from typing import NamedTuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from . import config
from .collaborative import ALS, fill_cold_scores
from .content_based import ContentBased
from .preprocessing import clean_text

ENGINES = ("hybrid", "content", "collaborative")


class UnknownTalkError(ValueError):
    """A talk ID that is not in the catalogue."""


class Result(NamedTuple):
    talks: pd.DataFrame   # best first, with every score that led to the ranking
    engine: str           # "hybrid", "content", "collaborative" or "popular"
    note: str             # says so when we could not do exactly what was asked


def scale(scores, seen):
    """Min-max scale each user's scores to 0..1, looking only at unseen talks."""
    low = np.where(seen, np.inf, scores).min(axis=1, keepdims=True)
    high = np.where(seen, -np.inf, scores).max(axis=1, keepdims=True)
    spread = np.where(high > low, high - low, 1)
    return np.where(seen, 0.0, (scores - low) / spread)


def blend(content, collaborative, seen, alpha):
    return alpha * scale(collaborative, seen) + (1 - alpha) * scale(content, seen)


class Recommender:
    """Loads the trained models and answers one user at a time."""

    def __init__(self, catalog, content, als, user_item, borrowing, alpha):
        self.catalog = catalog
        self.content = content
        self.als = als
        self.user_item = user_item
        self.borrowing = borrowing
        self.alpha = alpha
        self.has_data = np.asarray(user_item.sum(axis=0)).ravel() > 0
        self.position = {int(t): i for i, t in enumerate(catalog["talk_id"])}
        self.words = content.vectorizer.get_feature_names_out()

    @classmethod
    def load(cls, folder=config.MODELS_DIR):
        if not (folder / "settings.json").exists():
            raise FileNotFoundError("No trained models yet. Run first: python train.py")
        catalog = pd.read_csv(folder / "catalog.csv", keep_default_na=False)
        encoder, idf = joblib.load(folder / "tag_encoder.joblib")
        content = ContentBased(
            similarity=np.load(folder / "content_similarity.npy", mmap_mode="r"),
            transcript=sparse.load_npz(folder / "tfidf_transcript.npz"),
            summary=sparse.load_npz(folder / "tfidf_summary.npz"),
            tags=sparse.load_npz(folder / "tag_matrix.npz"),
            vectorizer=joblib.load(folder / "tfidf_vectorizer.joblib"),
            tag_encoder=encoder,
            tag_idf=idf,
        )
        settings = json.loads((folder / "settings.json").read_text())
        als = ALS(**settings["als"])
        als.item_factors = np.load(folder / "als_item_factors.npy")
        return cls(catalog, content, als, sparse.load_npz(folder / "user_item.npz"),
                   sparse.load_npz(folder / "borrowing.npz"), settings["alpha"])

    # ---- user input -------------------------------------------------------------

    def items(self, talk_ids):
        """Turn talk IDs into row positions. Unknown IDs raise UnknownTalkError."""
        unknown = [t for t in talk_ids if t not in self.position]
        if unknown:
            raise UnknownTalkError(f"Unknown talk ID: {', '.join(map(str, unknown))}")
        return sorted({self.position[t] for t in talk_ids})

    def check_topics(self, topics):
        known = set(self.content.tag_encoder.classes_)
        unknown = [t for t in topics if t not in known]
        if unknown:
            raise ValueError(f"Unknown topic: {', '.join(unknown)}")
        return list(topics)

    # ---- the two engines --------------------------------------------------------

    def content_scores(self, liked, topics, text):
        """Average of whichever signals the user gave, or None if there are none."""
        parts = []
        if liked:
            parts.append(self.content.score_likes(liked))
        if topics:
            parts.append(self.content.score_topics(topics))
        if text:
            parts.append(self.content.score_text(text))
        parts = [np.asarray(p) / p.max() for p in parts if p.max() > 0]
        return np.mean(parts, axis=0) if parts else None

    def collaborative_scores(self, liked):
        """ALS scores from likes alone, or None if no liked talk has user data."""
        known = [i for i in liked if self.has_data[i]]
        if not known:
            return None
        row = sparse.csr_matrix(
            (np.ones(len(known), dtype=np.float32), ([0] * len(known), known)),
            shape=(1, len(self.catalog)))
        return self.als.score(row)

    # ---- scores and ranking -----------------------------------------------------

    def recommend(self, liked=(), topics=(), text="", engine="hybrid", n=10, alpha=None,
                  hidden=(), max_minutes=None, years=None):
        """Rank all unseen talks for one user.

        liked, hidden   talk IDs the user liked, or does not want to see
        topics, text    chosen topics, and interests in the user's own words
        engine          "hybrid", "content" or "collaborative"
        alpha           weight of collaborative filtering in the hybrid, 0 to 1
        """
        if engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}")
        if n < 1:
            raise ValueError("n must be at least 1")
        alpha = self.alpha if alpha is None else alpha
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        liked, topics, text = self.items(liked), self.check_topics(topics), text.strip()

        size = len(self.catalog)
        seen = np.zeros((1, size), dtype=bool)
        seen[0, liked + self.items(hidden)] = True
        allowed = ~seen[0]
        note = ""
        content = self.content_scores(liked, topics, text) if engine != "collaborative" else None
        collaborative = self.collaborative_scores(liked) if engine != "content" else None
        content_part = np.zeros(size) if content is None else scale(content[None], seen)[0]
        collaborative_part = np.zeros(size)

        if engine == "collaborative":
            allowed &= self.has_data      # on its own, this engine knows no other talks
            if collaborative is None:
                allowed[:] = False
                note = ("Collaborative filtering needs at least one liked talk that TED users "
                        "had favourited by September 2012.")
            else:
                known_only = seen | ~self.has_data
                collaborative_part = scale(collaborative, known_only)[0]
            used, final = "collaborative", collaborative_part
        elif content is None and collaborative is None:
            note = "We know nothing about you yet, so these are the most viewed talks."
            if text:
                note = "No talk matches your words, so these are the most viewed talks."
            views = np.log1p(self.catalog["views"].to_numpy(dtype=float))
            used, final = "popular", scale(views[None], seen)[0]
        elif collaborative is None:
            used, final = "content", content_part
            if engine == "hybrid":
                note = ("Based on content only: there is no user data for the talks you liked."
                        if liked else
                        "Based on content only: like a talk to add what similar users enjoyed.")
        else:
            filled = fill_cold_scores(collaborative, self.borrowing, self.has_data)
            collaborative_part = scale(filled, seen)[0]
            used, final = "hybrid", alpha * collaborative_part + (1 - alpha) * content_part

        if max_minutes is not None:
            allowed &= (self.catalog["minutes"] <= max_minutes).to_numpy()
        if years is not None:
            allowed &= self.catalog["year"].between(*years).to_numpy()
        order = np.argsort(-np.where(allowed, final, -np.inf), kind="stable")
        order = order[:min(n, int(allowed.sum()))]
        if len(order) == 0 and not note:
            note = "No talk fits these filters. Try a longer length or more years."

        talks = self.catalog.iloc[order].copy()
        talks["score"] = final[order]
        talks["content_score"] = content_part[order]
        talks["collaborative_score"] = collaborative_part[order]
        talks["borrowed"] = ~self.has_data[order] & (used == "hybrid")
        talks["reasons"] = [self.explain(i, liked, topics, text, used) for i in order]
        return Result(talks.reset_index(drop=True), used, note)

    # ---- explanations -----------------------------------------------------------

    def explain(self, item, liked, topics, text, engine):
        """Plain-language reasons, taken only from evidence the engine really used."""
        reasons = []
        titles = self.catalog["title"]
        if engine in ("hybrid", "content"):
            own_topics = self.catalog["topics"].iat[item].split("|")
            chosen = [t for t in topics if t in own_topics]
            if chosen:
                reasons.append("Matches your topics: " + ", ".join(chosen))
            if text:
                query = self.content.vectorizer.transform([clean_text(text)])
                words = self.top_words(query.multiply(
                    self.content.transcript[item] + self.content.summary[item]))
                if words:
                    reasons.append("Mentions your words: " + ", ".join(words))
            if liked:
                closeness = np.asarray(self.content.similarity[item])[liked]
                closest = liked[int(closeness.argmax())]
                words = self.shared_words(item, closest)
                if closeness.max() >= config.CLEARLY_SIMILAR and words:
                    reasons.append(
                        f"Similar to “{titles.iat[closest]}”: both mention {', '.join(words)}")
        if engine in ("hybrid", "collaborative") and liked:
            both = (self.user_item[:, liked].T @ self.user_item[:, [item]]).toarray().ravel()
            if both.max() >= config.ENOUGH_SHARED_USERS:
                partner = titles.iat[liked[int(both.argmax())]]
                reasons.append(f"{int(both.max())} TED users favourited both this and “{partner}”")
        return reasons

    def evidence(self, talk_id, liked):
        """What connects a talk to each liked talk: one row per liked talk, closest first."""
        item, = self.items([talk_id])
        liked = self.items(liked)
        both = (self.user_item[:, liked].T @ self.user_item[:, [item]]).toarray().ravel()
        return pd.DataFrame({
            "liked_talk": self.catalog["title"].iloc[liked].to_list(),
            "similarity": np.asarray(self.content.similarity[item])[liked],
            "shared_users": both.astype(int),
            "shared_words": [", ".join(self.shared_words(item, i)) for i in liked],
        }).sort_values("similarity", ascending=False, ignore_index=True)

    def lenders(self, talk_id):
        """The talks whose collaborative scores a new talk borrows, and their weights."""
        item, = self.items([talk_id])
        row = self.borrowing[[item]].tocsr()
        return pd.DataFrame({
            "talk": self.catalog["title"].iloc[row.indices].to_list(), "weight": row.data,
        }).sort_values("weight", ascending=False, ignore_index=True)

    def shared_words(self, a, b):
        """The words that add most to the similarity of two talks."""
        text, weights = self.content, config.CONTENT_WEIGHTS
        return self.top_words(
            weights["transcript"] * text.transcript[a].multiply(text.transcript[b])
            + weights["summary"] * text.summary[a].multiply(text.summary[b]))

    def top_words(self, weights, n=3):
        """The n words with the highest weight in a one-row matrix, without near-repeats."""
        weights = weights.tocsr()
        words = []
        for i in weights.indices[np.argsort(-weights.data)]:
            word = self.words[i]
            if not any(word in w or w in word for w in words):   # skip "brain" after "brain cells"
                words.append(word)
            if len(words) == n:
                break
        return words
