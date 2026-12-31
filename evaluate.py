"""Milestone 3 (Module 5): test every approach on hidden data, write reports/evaluation/.

    python evaluate.py        (run train.py first)

Experiments
  1. features     Which text features best find TED's own related talks?
  2. recommenders Which recommender best finds the hidden favourites of real users?
  3. cold_start   Can we recommend talks nobody has favourited yet?
  4. history      Does the winner depend on how many favourites a user has?
"""

import tedrec  # noqa: F401  (first, see tedrec/__init__.py)
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse

from tedrec import charts, config, evaluation, features
from tedrec.collaborative import ALS, ItemKNN, Popularity, borrowing_matrix, fill_cold_scores
from tedrec.content_based import similarity_matrix
from tedrec.hybrid import blend
from tedrec.preprocessing import load_processed

KS = (5, 10, 20)
REPORTS = config.REPORTS_DIR / "evaluation"


def load():
    models = config.MODELS_DIR
    clean, _ = load_processed()
    matrices = {n: sparse.load_npz(models / f"{n}.npz")
                for n in ("tfidf_transcript", "tfidf_summary", "tag_matrix", "user_item")}
    return clean, matrices, np.load(models / "content_similarity.npy")


def feature_experiment(clean, matrices, similarity):
    related = evaluation.related_talk_matrix(clean)
    _, rows = evaluation.halves(len(clean), config.SEED)      # the half not used for tuning
    rows = rows[related[rows].any(axis=1)]
    word2vec = np.load(config.MODELS_DIR / "word2vec_talks.npy")
    options = {
        "Topics only": similarity_matrix(matrices["tag_matrix"]),
        "TF-IDF title + description": similarity_matrix(matrices["tfidf_summary"]),
        "Word2Vec transcript": similarity_matrix(word2vec),
        "TF-IDF transcript": similarity_matrix(matrices["tfidf_transcript"]),
        "TF-IDF blend (final)": similarity,
    }
    table = []
    for name, matrix in options.items():
        ranked = evaluation.top_k(matrix[rows], 10)
        metrics = evaluation.ranking_metrics(ranked, related[rows], 10)
        table.append({"features": name, **{f"{m}@10": v.mean() for m, v in metrics.items()}})
    return pd.DataFrame(table), len(rows)


def recommender_experiment(user_item, similarity):
    train, val, test = evaluation.split_favourites(
        user_item, config.MIN_FAVOURITES_FOR_TEST, config.SEED)
    known = (train + val).tocsr()            # settings are fixed now, so learn from both
    users = np.flatnonzero(np.diff(test.indptr))
    mine, seen, hidden = known[users], known[users].toarray() > 0, test[users].toarray() > 0

    als = ALS(**config.ALS, seed=config.SEED).fit(known)
    collaborative = als.user_vectors(mine) @ als.item_factors.T
    content = evaluation.mean_similarity(mine, similarity)
    scores = {
        "Random": np.random.default_rng(config.SEED).random(seen.shape),
        "Popularity": Popularity().fit(known).score(mine),
        "Content-based": content,
        "Item-kNN (collaborative)": ItemKNN(**config.KNN).fit(known).score(mine),
        "ALS (collaborative)": collaborative,
        "Hybrid (final)": blend(content, collaborative, seen, config.HYBRID_ALPHA),
    }
    table, per_user = [], {}
    for name, score in scores.items():
        ranked = evaluation.rank_unseen(score, seen, max(KS))
        for k in KS:
            metrics = evaluation.ranking_metrics(ranked, hidden, k)
            table.append({"model": name, "k": k,
                          **{m: v.mean() for m, v in metrics.items()},
                          "coverage": evaluation.coverage(ranked, k, seen.shape[1])})
            if k == 10:
                per_user[name] = metrics["ndcg"]
    # The best possible precision is below 1 because most users have few hidden talks.
    best_precision = {k: (np.minimum(hidden.sum(axis=1), k) / k).mean() for k in KS}
    return pd.DataFrame(table), pd.DataFrame(per_user), seen.sum(axis=1), best_precision


def cold_start_experiment(user_item, similarity):
    """Pretend 20% of talks are brand new: delete all their favourites, then rank them."""
    rng = np.random.default_rng(config.SEED)
    known, new = evaluation.pretend_new(user_item, "test", config.SEED)
    hidden = user_item.toarray()[:, new] > 0
    users = np.flatnonzero(
        (np.diff(known.indptr) >= config.MIN_FAVOURITES_FOR_TEST) & hidden.any(axis=1))
    hidden = hidden[users]

    als = ALS(**config.ALS, seed=config.SEED).fit(known)
    raw = als.user_vectors(known[users]) @ als.item_factors.T
    borrowing = borrowing_matrix(similarity, ~new, config.COLD_START_NEIGHBOURS)
    borrowed = fill_cold_scores(raw, borrowing, ~new)[:, new]
    content = evaluation.mean_similarity(known[users], similarity)[:, new]
    nothing_seen = np.zeros_like(hidden)
    scores = {
        "Random": rng.random(hidden.shape),
        "ALS alone": raw[:, new],           # all zeros: ALS cannot rank new talks
        "Content-based": content,
        "ALS with borrowed scores": borrowed,
        "Hybrid (final)": blend(content, borrowed, nothing_seen, config.HYBRID_ALPHA),
    }
    table, per_user = [], {}
    for name, score in scores.items():
        if name == "ALS alone":              # ties everywhere, so this equals guessing
            score = score + 1e-9 * rng.random(hidden.shape)
        metrics = evaluation.ranking_metrics(evaluation.top_k(score, 10), hidden, 10)
        table.append({"model": name, **{f"{m}@10": v.mean() for m, v in metrics.items()}})
        per_user[name] = metrics["ndcg"]
    return pd.DataFrame(table), pd.DataFrame(per_user), int(new.sum())


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    clean, matrices, similarity = load()
    user_item = matrices["user_item"]
    warm = np.flatnonzero(np.asarray(user_item.sum(axis=0)).ravel() > 0)
    favourites, close = user_item[:, warm], similarity[np.ix_(warm, warm)]

    (table1, n_talks), (table2, per_user, history, best), (table3, per_cold_user, n_new) = Parallel(
        n_jobs=3, max_nbytes=None)([
            delayed(feature_experiment)(clean, matrices, similarity),
            delayed(recommender_experiment)(favourites, close),
            delayed(cold_start_experiment)(favourites, close),
        ])

    groups = pd.cut(history, [0, 5, 10, 20, 50, 10_000],
                    labels=["up to 5", "6-10", "11-20", "21-50", "over 50"])
    table4 = per_user.groupby(groups, observed=True).mean()
    table4.insert(0, "users", per_user.groupby(groups, observed=True).size())
    table4.index.name = "known_favourites"

    table1.round(4).to_csv(REPORTS / "features.csv", index=False)
    table2.round(4).to_csv(REPORTS / "recommenders.csv", index=False)
    table3.round(4).to_csv(REPORTS / "cold_start.csv", index=False)
    table4.round(4).to_csv(REPORTS / "history.csv")

    print(f"\n1. Text features, {n_talks:,} test talks\n{table1.round(3).to_string(index=False)}")
    at10 = table2[table2["k"] == 10].drop(columns="k")
    print(f"\n2. Recommenders, {len(per_user):,} users, {len(warm):,} talks, K=10"
          f"\n{at10.round(3).to_string(index=False)}")
    print("Best possible precision:", {k: round(float(v), 3) for k, v in best.items()})
    comparisons = []
    for test, results, rivals in (
            ("all talks", per_user, ("ALS (collaborative)", "Item-kNN (collaborative)",
                                     "Content-based", "Popularity")),
            ("new talks", per_cold_user, ("ALS with borrowed scores", "Content-based"))):
        for rival in rivals:
            difference = (results["Hybrid (final)"] - results[rival]).to_numpy()
            low, high = evaluation.confidence_interval(difference, config.SEED)
            comparisons.append({"test": test, "hybrid_minus": rival,
                                "ndcg@10_difference": difference.mean(),
                                "ci_low": low, "ci_high": high})
    comparisons = pd.DataFrame(comparisons)
    comparisons.round(4).to_csv(REPORTS / "differences.csv", index=False)
    print(comparisons.round(4).to_string(index=False))
    print(f"\n3. Cold start, {len(per_cold_user):,} users, {n_new} talks treated as new"
          f"\n{table3.round(3).to_string(index=False)}")
    print(f"\n4. NDCG@10 by number of known favourites\n{table4.round(3).to_string()}")

    charts.metric_bars(at10.set_index("model")[["precision", "recall", "ndcg", "map"]],
                       "Hybrid (final)", "Finding the hidden favourites of real users (top 10)",
                       REPORTS / "recommenders.png")
    charts.metric_bars(table1.set_index("features")[["recall@10", "ndcg@10"]],
                       "TF-IDF blend (final)", "Finding the talks TED lists as related (top 10)",
                       REPORTS / "features.png")
    charts.metric_bars(table3.set_index("model")[["recall@10", "ndcg@10"]],
                       "Hybrid (final)", "Finding favourites among brand-new talks (top 10)",
                       REPORTS / "cold_start.png")
    charts.history_lines(table4, REPORTS / "history.png")
    print(f"\nTables and charts saved in {REPORTS}")


if __name__ == "__main__":
    main()
