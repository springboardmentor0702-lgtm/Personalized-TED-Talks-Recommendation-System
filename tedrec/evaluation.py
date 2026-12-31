"""Module 5: Evaluation Metrics. Are the hidden favourites near the top of the list?"""

import numpy as np
from scipy import sparse


def split_favourites(matrix, min_favourites, seed, test_share=0.2, val_share=0.1):
    """Hide some favourites of every active user. Returns train, validation, test.

    Users with too few favourites stay entirely in training.
    """
    rng = np.random.default_rng(seed)
    parts = {"train": ([], []), "val": ([], []), "test": ([], [])}
    for user in range(matrix.shape[0]):
        talks = rng.permutation(matrix.indices[matrix.indptr[user]:matrix.indptr[user + 1]])
        n_test = n_val = 0
        if len(talks) >= min_favourites:
            n_test = max(1, round(len(talks) * test_share))
            n_val = max(1, round(len(talks) * val_share))
        for name, chosen in (("test", talks[:n_test]), ("val", talks[n_test:n_test + n_val]),
                             ("train", talks[n_test + n_val:])):
            parts[name][0].extend([user] * len(chosen))
            parts[name][1].extend(chosen)
    return [
        sparse.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), matrix.shape)
        for r, c in (parts["train"], parts["val"], parts["test"])
    ]


def top_k(scores, k):
    """Column numbers of the k highest scores in each row, best first."""
    best = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, best, axis=1), axis=1, kind="stable")
    return np.take_along_axis(best, order, axis=1)


def ranking_metrics(ranked, relevant, k):
    """Precision, Recall, NDCG, MAP and Hit Rate at k, one value per row.

    ranked:   (rows x at least k) recommended talks, best first
    relevant: (rows x talks) True where the talk is a hidden favourite
    """
    hits = np.take_along_axis(relevant, ranked[:, :k], axis=1).astype(float)
    n_relevant = relevant.sum(axis=1)
    if (n_relevant == 0).any():
        raise ValueError("Every row needs at least one relevant talk.")
    positions = np.arange(1, k + 1)
    discount = 1 / np.log2(positions + 1)
    ideal = np.cumsum(discount)[np.minimum(n_relevant, k) - 1]
    precision_so_far = np.cumsum(hits, axis=1) / positions
    return {
        "precision": hits.mean(axis=1),
        "recall": hits.sum(axis=1) / n_relevant,
        "ndcg": (hits * discount).sum(axis=1) / ideal,
        "map": (precision_so_far * hits).sum(axis=1) / np.minimum(n_relevant, k),
        "hit_rate": (hits.sum(axis=1) > 0).astype(float),
    }


def coverage(ranked, k, n_items):
    """Share of all talks that appear in at least one user's top k."""
    return len(np.unique(ranked[:, :k])) / n_items


def confidence_interval(differences, seed, rounds=1000):
    """95% bootstrap interval for a mean difference between two models."""
    rng = np.random.default_rng(seed)
    n = len(differences)
    means = [differences[rng.integers(0, n, n)].mean() for _ in range(rounds)]
    return np.percentile(means, [2.5, 97.5])


def rank_unseen(scores, seen, k):
    """Top k talks per user, never repeating a talk the user already favourited."""
    return top_k(np.where(seen, -np.inf, scores), k)


def related_talk_matrix(clean):
    """True where TED itself lists talk j as related to talk i."""
    position = {str(t): i for i, t in enumerate(clean["talk_id"])}
    related = np.zeros((len(clean), len(clean)), dtype=bool)
    for i, ids in enumerate(clean["related_ids"]):
        for talk_id in str(ids).split("|"):
            j = position.get(talk_id)
            if j is not None and j != i:
                related[i, j] = True
    return related


def halves(n, seed):
    """Split row numbers 0..n-1 into two random halves: validation and test."""
    order = np.random.default_rng(seed).permutation(n)
    return order[: n // 2], order[n // 2:]


def mean_similarity(liked, similarity):
    """Content score for many users at once: mean similarity to each user's liked talks."""
    counts = np.maximum(np.asarray(liked.sum(axis=1)).reshape(-1, 1), 1)
    return np.asarray(liked @ similarity) / counts


def pretend_new(matrix, group, seed, share=0.2):
    """Delete every favourite of some talks, as if they had just been published.

    `group` picks which talks: tuning uses "val" and the final test uses "test", and
    these two groups never overlap. Returns the remaining favourites and a True/False
    array of the pretend-new talks.
    """
    order = np.random.default_rng(seed).permutation(matrix.shape[1])
    size = int(matrix.shape[1] * share)
    new = np.zeros(matrix.shape[1], dtype=bool)
    new[order[:size] if group == "val" else order[-size:]] = True
    known = (matrix @ sparse.diags((~new).astype(np.float32))).tocsr()
    known.eliminate_zeros()
    return known, new
