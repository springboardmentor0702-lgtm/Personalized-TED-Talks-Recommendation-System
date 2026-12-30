"""Module 4b: Collaborative Filtering. 'People who liked what you liked also liked ...'

Main model: ALS matrix factorization for implicit feedback
(Hu, Koren & Volinsky, 2008). The user-item matrix R (users x talks) is approximated by
U x V^T, where every user and every talk is a short list of numbers ("factors").

A favourite is a "yes". A missing favourite is not a "no": the user may never have seen
the talk. So known favourites get high confidence (1 + alpha) and everything else gets
low confidence (1).
"""

import numpy as np
from scipy import sparse


class ALS:
    def __init__(self, factors, reg, alpha, iterations, seed=42):
        self.factors, self.reg, self.alpha = factors, reg, alpha
        self.iterations, self.seed = iterations, seed

    def _solve(self, fixed, matrix):
        """Best factors for each row of `matrix` while the other side stays fixed."""
        shared = fixed.T @ fixed + self.reg * np.eye(self.factors, dtype=np.float32)
        solved = np.zeros((matrix.shape[0], self.factors), dtype=np.float32)
        for row in range(matrix.shape[0]):
            liked = matrix.indices[matrix.indptr[row]:matrix.indptr[row + 1]]
            if len(liked) == 0:
                continue
            chosen = fixed[liked]
            left = shared + self.alpha * (chosen.T @ chosen)
            right = (1 + self.alpha) * chosen.sum(axis=0)
            solved[row] = np.linalg.solve(left, right)
        return solved

    def fit(self, matrix):
        rng = np.random.default_rng(self.seed)
        by_talk = matrix.T.tocsr()
        self.item_factors = rng.normal(0, 0.1, (matrix.shape[1], self.factors)).astype(np.float32)
        self.item_factors[np.diff(by_talk.indptr) == 0] = 0   # no favourites, no factors
        for _ in range(self.iterations):
            self.user_factors = self._solve(self.item_factors, matrix)
            self.item_factors = self._solve(self.user_factors, by_talk)
        return self

    def user_vectors(self, matrix):
        """Factors for new users from their likes alone, without retraining ('fold-in')."""
        return self._solve(self.item_factors, matrix)

    def score(self, matrix):
        return self.user_vectors(matrix) @ self.item_factors.T


class ItemKNN:
    """Two talks are alike if the same users favourited both. Used for comparison."""

    def __init__(self, neighbours=50, shrink=10.0):
        self.neighbours, self.shrink = neighbours, shrink

    def fit(self, matrix):
        both = (matrix.T @ matrix).toarray()
        likes = both.diagonal().copy()
        np.fill_diagonal(both, 0)
        self.similarity = both / (np.sqrt(np.outer(likes, likes)) + self.shrink)
        if self.neighbours < len(likes):
            cut = -np.partition(-self.similarity, self.neighbours, axis=0)[self.neighbours]
            self.similarity[self.similarity < cut] = 0
        return self

    def score(self, matrix):
        return np.asarray(matrix @ self.similarity)


class Popularity:
    """Baseline: recommend the most favourited talks to everyone."""

    def fit(self, matrix):
        self.counts = np.asarray(matrix.sum(axis=0)).ravel()
        return self

    def score(self, matrix):
        return np.tile(self.counts, (matrix.shape[0], 1))


def borrowing_matrix(similarity, has_data, neighbours):
    """How talks without favourites (cold start) borrow a score from similar talks.

    Row i says where talk i gets its collaborative score from. A talk with favourites
    uses its own score. A talk without any uses the average of its most similar talks
    that do have favourites, where closer talks count more.
    """
    n = len(has_data)
    cold, warm = np.flatnonzero(~has_data), np.flatnonzero(has_data)
    own = sparse.csr_matrix((np.ones(len(warm)), (warm, warm)), shape=(n, n))
    if len(cold) == 0:
        return own
    block = np.asarray(similarity[cold][:, warm])
    neighbours = min(neighbours, len(warm))
    nearest = np.argpartition(-block, neighbours - 1, axis=1)[:, :neighbours]
    weights = np.take_along_axis(block, nearest, axis=1).clip(min=1e-6)
    weights = weights / weights.sum(axis=1, keepdims=True)
    borrowed = sparse.csr_matrix(
        (weights.ravel(), (np.repeat(cold, neighbours), warm[nearest].ravel())), shape=(n, n))
    return (own + borrowed).tocsr()


def fill_cold_scores(scores, borrowing, has_data, stretch=True):
    """Apply the borrowing matrix to scores (users x talks).

    An average is always less extreme than the numbers it is made of, so borrowed scores
    bunch up in the middle and new talks would almost never reach the top. `stretch`
    gives them the same mean and spread as the talks with real data, for each user.
    """
    filled = np.asarray((borrowing @ scores.T).T)
    if stretch and not has_data.all():
        warm, cold = filled[:, has_data], filled[:, ~has_data]
        spread = warm.std(axis=1, keepdims=True) / (cold.std(axis=1, keepdims=True) + 1e-12)
        filled[:, ~has_data] = ((cold - cold.mean(axis=1, keepdims=True)) * spread
                                + warm.mean(axis=1, keepdims=True))
    return filled
