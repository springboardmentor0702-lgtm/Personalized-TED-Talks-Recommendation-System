"""Choose the settings in tedrec/config.py. Uses validation data only, never test data.

    python tune.py                 everything, about 15 minutes (run train.py first)
    python tune.py --reuse-grid    keep the saved ALS results, which are the slow part
"""

import tedrec  # noqa: F401  (first, see tedrec/__init__.py)
import argparse
import itertools

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse

from tedrec import charts, config, evaluation, features
from tedrec.collaborative import ALS, ItemKNN, borrowing_matrix, fill_cold_scores
from tedrec.content_based import similarity_matrix
from tedrec.hybrid import blend
from tedrec.preprocessing import load_processed

K = 10


def tune_content(clean, transcript, summary, tags):
    """Which mix of transcript, summary and tags best finds TED's own related talks?"""
    related = evaluation.related_talk_matrix(clean)
    rows, _ = evaluation.halves(len(clean), config.SEED)
    rows = rows[related[rows].any(axis=1)]
    parts = [similarity_matrix(m)[rows] for m in (transcript, summary, tags)]
    results = []
    for a, b in itertools.product(range(0, 11), repeat=2):
        if a + b > 10:
            continue
        w = (a / 10, b / 10, (10 - a - b) / 10)
        ranked = evaluation.top_k(sum(wi * p for wi, p in zip(w, parts)), K)
        metrics = evaluation.ranking_metrics(ranked, related[rows], K)
        results.append((*w, metrics["ndcg"].mean(), metrics["recall"].mean()))
    return pd.DataFrame(results, columns=["transcript", "summary", "tags", "ndcg", "recall"])


def compare_word2vec(clean, tfidf_vectors):
    """TF-IDF counts shared words, Word2Vec compares meanings. Which works better here,
    and does adding Word2Vec to TF-IDF help?"""
    related = evaluation.related_talk_matrix(clean)
    rows, _ = evaluation.halves(len(clean), config.SEED)
    rows = rows[related[rows].any(axis=1)]
    tfidf = similarity_matrix(tfidf_vectors)[rows]
    word2vec = similarity_matrix(np.load(config.MODELS_DIR / "word2vec_talks.npy"))[rows]
    results = []
    for share in (0, 0.1, 0.2, 0.3, 0.5, 1):
        ranked = evaluation.top_k((1 - share) * tfidf + share * word2vec, K)
        metrics = evaluation.ranking_metrics(ranked, related[rows], K)
        results.append((share, metrics["ndcg"].mean(), metrics["recall"].mean()))
    return pd.DataFrame(results, columns=["word2vec_share", "ndcg", "recall"])


def try_als(train, val, users, factors, reg, alpha):
    als = ALS(factors, reg, alpha, iterations=8, seed=config.SEED).fit(train)
    scores = als.user_factors[users] @ als.item_factors.T
    ranked = evaluation.rank_unseen(scores, train[users].toarray() > 0, K)
    metrics = evaluation.ranking_metrics(ranked, val[users].toarray() > 0, K)
    return factors, reg, alpha, metrics["ndcg"].mean(), metrics["recall"].mean()


def try_knn(train, val, users, neighbours, shrink):
    scores = ItemKNN(neighbours, shrink).fit(train).score(train[users])
    ranked = evaluation.rank_unseen(scores, train[users].toarray() > 0, K)
    metrics = evaluation.ranking_metrics(ranked, val[users].toarray() > 0, K)
    return neighbours, shrink, metrics["ndcg"].mean(), metrics["recall"].mean()


def tune_cold_start(train, val, similarity, als_settings, alpha):
    """How should pretend-new talks borrow their collaborative score?

    ndcg_new: ranking only the new talks. ndcg_all: ranking new and old talks together,
    where the right answers are the hidden favourites of both kinds.
    """
    known, new = evaluation.pretend_new(train, "val", config.SEED)
    answers = (val + (train - known)).tocsr()
    answers.eliminate_zeros()
    answer_table = answers.toarray() > 0
    users = np.flatnonzero((np.diff(known.indptr) >= 3) & answer_table[:, new].any(axis=1))
    seen, answer_table = known[users].toarray() > 0, answer_table[users]
    model = ALS(**als_settings, seed=config.SEED).fit(known)
    raw = model.user_factors[users] @ model.item_factors.T
    content = evaluation.mean_similarity(known[users], similarity)
    only_new = seen | ~new
    rows = []
    for neighbours, stretch in itertools.product((5, 10, 20, 50), (False, True)):
        filled = fill_cold_scores(raw, borrowing_matrix(similarity, ~new, neighbours), ~new, stretch)
        everything = evaluation.rank_unseen(blend(content, filled, seen, alpha), seen, K)
        among_new = evaluation.rank_unseen(blend(content, filled, only_new, alpha), only_new, K)
        rows.append((
            neighbours, stretch,
            evaluation.ranking_metrics(among_new, answer_table & new, K)["ndcg"].mean(),
            evaluation.ranking_metrics(everything, answer_table, K)["ndcg"].mean(),
            new[everything].mean()))
    print(f"Cold start: {len(users):,} users. Share of right answers that are new talks: "
          f"{answer_table[:, new].sum() / answer_table.sum():.0%}")
    return pd.DataFrame(rows, columns=["neighbours", "stretch", "ndcg_new", "ndcg_all", "share_new"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-grid", action="store_true")
    reuse_grid = parser.parse_args().reuse_grid
    clean, _ = load_processed()
    models = config.MODELS_DIR
    transcript, summary, tags = (
        sparse.load_npz(models / f"{n}.npz") for n in ("tfidf_transcript", "tfidf_summary", "tag_matrix"))
    config.REPORTS_DIR.mkdir(exist_ok=True)

    content = tune_content(clean, transcript, summary, tags)
    content.round(4).to_csv(config.REPORTS_DIR / "tuning_content_weights.csv", index=False)
    print(content.nlargest(6, "ndcg").round(4).to_string(index=False), flush=True)
    best = content.loc[content["ndcg"].idxmax()]
    weights = {k: best[k] for k in ("transcript", "summary", "tags")}
    vectors = features.combine(transcript, summary, tags, weights)
    word2vec = compare_word2vec(clean, vectors)
    word2vec.round(4).to_csv(config.REPORTS_DIR / "tuning_word2vec.csv", index=False)
    print(word2vec.round(4).to_string(index=False), flush=True)

    user_item = sparse.load_npz(models / "user_item.npz")
    warm = np.flatnonzero(np.asarray(user_item.sum(axis=0)).ravel() > 0)
    train, val, _ = evaluation.split_favourites(
        user_item[:, warm], config.MIN_FAVOURITES_FOR_TEST, config.SEED)
    users = np.flatnonzero(np.diff(val.indptr))
    grid_file = config.REPORTS_DIR / "tuning_als.csv"
    if reuse_grid and grid_file.exists():
        als = pd.read_csv(grid_file)
    else:
        grid = itertools.product((32, 64, 128, 192), (50.0, 100.0, 200.0, 400.0),
                                 (5.0, 10.0, 20.0, 40.0))
        als = pd.DataFrame(
            Parallel(n_jobs=5)(delayed(try_als)(train, val, users, *g) for g in grid),
            columns=["factors", "reg", "alpha", "ndcg", "recall"])
        als.round(4).to_csv(grid_file, index=False)
    print(als.nlargest(8, "ndcg").round(4).to_string(index=False), flush=True)
    # More factors keep helping a little. Take the smallest model within 2% of the best.
    good = als[als["ndcg"] >= 0.98 * als["ndcg"].max()].sort_values(["factors", "ndcg"],
                                                                     ascending=[True, False])
    best_als = good.iloc[0]
    print("Chosen:", best_als.round(4).to_dict(), flush=True)

    # The rival model gets the same care, otherwise the later comparison would be unfair.
    knn = pd.DataFrame(
        [try_knn(train, val, users, *g)
         for g in itertools.product((20, 50, 100, 200), (10.0, 50.0, 100.0))],
        columns=["neighbours", "shrink", "ndcg", "recall"])
    knn.round(4).to_csv(config.REPORTS_DIR / "tuning_knn.csv", index=False)
    print(knn.nlargest(4, "ndcg").round(4).to_string(index=False), flush=True)

    similarity = similarity_matrix(vectors[warm])
    seen = train[users].toarray() > 0
    content_scores = evaluation.mean_similarity(train[users], similarity)
    als_settings = dict(factors=int(best_als["factors"]), reg=float(best_als["reg"]),
                        alpha=float(best_als["alpha"]), iterations=config.ALS["iterations"])
    model = ALS(**als_settings, seed=config.SEED).fit(train)
    collaborative = model.user_factors[users] @ model.item_factors.T
    rows = []
    for alpha in np.arange(0, 1.01, 0.1):
        ranked = evaluation.rank_unseen(blend(content_scores, collaborative, seen, alpha), seen, K)
        metrics = evaluation.ranking_metrics(ranked, val[users].toarray() > 0, K)
        rows.append((round(alpha, 1), metrics["ndcg"].mean(), metrics["recall"].mean(),
                     evaluation.coverage(ranked, K, len(warm))))
    blends = pd.DataFrame(rows, columns=["alpha", "ndcg", "recall", "coverage"])
    blends.round(4).to_csv(config.REPORTS_DIR / "tuning_alpha.csv", index=False)
    print(blends.round(4).to_string(index=False), flush=True)

    # Same 2% rule: among equally good weights, take the one that shows the most different talks.
    good = blends[blends["ndcg"] >= 0.98 * blends["ndcg"].max()]
    best_alpha = float(good.loc[good["coverage"].idxmax(), "alpha"])
    print("Chosen blend weight:", best_alpha, flush=True)
    charts.blend_weight(blends, best_alpha, config.REPORTS_DIR / "tuning_alpha.png")

    cold = tune_cold_start(train, val, similarity, als_settings, best_alpha)
    cold.round(4).to_csv(config.REPORTS_DIR / "tuning_cold_start.csv", index=False)
    print(cold.round(4).to_string(index=False))
    print(f"{len(users):,} validation users, {len(warm):,} talks with favourites")


if __name__ == "__main__":
    main()
