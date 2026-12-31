"""Module 3: vectors, matrices and the split into training, validation and test."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.preprocessing import normalize

from tedrec import evaluation, features


def test_dot_product_of_combined_vectors_is_the_weighted_similarity():
    rng = np.random.default_rng(0)
    parts = [sparse.csr_matrix(normalize(rng.random((4, 5)))) for _ in range(3)]
    weights = dict(transcript=0.5, summary=0.3, tags=0.2)
    combined = features.combine(*parts, weights)
    expected = sum(w * (p @ p.T).toarray() for w, p in zip(weights.values(), parts))
    np.testing.assert_allclose((combined @ combined.T).toarray(), expected, rtol=1e-5)


def test_rare_topics_count_more():
    clean = pd.DataFrame({"topics": ["science|bees", "science", "science", ""]})
    encoder, idf, tags = features.fit_tags(clean)
    weight = dict(zip(encoder.classes_, idf))
    assert weight["bees"] > weight["science"]
    assert tags[3].nnz == 0                             # a talk without topics is allowed


def test_user_item_matrix_has_users_as_rows_and_talks_as_columns():
    clean = pd.DataFrame({"talk_id": [70, 50, 60]})
    favourites = pd.DataFrame({"user": [0, 0, 1], "talk_id": [50, 60, 70]})
    np.testing.assert_array_equal(
        features.user_item_matrix(favourites, clean).toarray(), [[0, 1, 1], [1, 0, 0]])


@pytest.fixture
def favourites():
    matrix = sparse.random(200, 40, density=0.2, format="csr", random_state=0)
    matrix.data[:] = 1
    return matrix


def test_split_never_shares_or_loses_a_favourite(favourites):
    train, val, test = evaluation.split_favourites(favourites, 5, seed=1)
    assert (train + val + test != favourites).nnz == 0    # nothing lost, nothing twice
    active = np.diff(favourites.indptr) >= 5
    assert (np.diff(test.indptr)[active] >= 1).all() and (np.diff(val.indptr)[active] >= 1).all()
    assert np.diff(test.indptr)[~active].sum() == 0       # small users stay in training


def test_pretend_new_talks_lose_all_favourites_and_groups_do_not_overlap(favourites):
    known, new_for_tuning = evaluation.pretend_new(favourites, "val", seed=1)
    _, new_for_test = evaluation.pretend_new(favourites, "test", seed=1)
    assert known[:, new_for_tuning].nnz == 0
    assert known.nnz == favourites[:, ~new_for_tuning].nnz
    assert not (new_for_tuning & new_for_test).any()
