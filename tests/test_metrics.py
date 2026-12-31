"""Module 5: the metrics, checked against examples worked out by hand."""

import numpy as np
import pytest

from tedrec.evaluation import (confidence_interval, coverage, rank_unseen, ranking_metrics,
                               related_talk_matrix, top_k)


def one_user(ranked, relevant, k, n_talks=8):
    answers = np.zeros((1, n_talks), dtype=bool)
    answers[0, relevant] = True
    return {m: v[0] for m, v in ranking_metrics(np.array([ranked]), answers, k).items()}


def test_worked_example():
    """Five recommendations, hits at places 1 and 4, three hidden favourites in total."""
    result = one_user(ranked=[0, 1, 2, 3, 4], relevant=[0, 3, 7], k=5)
    assert result["precision"] == pytest.approx(2 / 5)
    assert result["recall"] == pytest.approx(2 / 3)
    # Average precision: (1/1 at place 1 + 2/4 at place 4) / 3 hidden favourites
    assert result["map"] == pytest.approx((1 + 0.5) / 3)
    # DCG: 1/log2(2) + 1/log2(5). Best possible: hits at places 1, 2 and 3
    best = 1 / np.log2(2) + 1 / np.log2(3) + 1 / np.log2(4)
    assert result["ndcg"] == pytest.approx((1 + 1 / np.log2(5)) / best)
    assert result["hit_rate"] == 1


def test_perfect_and_useless_lists():
    perfect = one_user([2, 5], relevant=[2, 5], k=2)
    assert all(value == pytest.approx(1) for value in perfect.values())
    useless = one_user([0, 1], relevant=[2, 5], k=2)
    assert all(value == 0 for value in useless.values())


def test_ndcg_and_map_reward_hits_near_the_top():
    early, late = one_user([1, 2, 3], [1], 3), one_user([2, 3, 1], [1], 3)
    assert early["precision"] == late["precision"] and early["recall"] == late["recall"]
    assert early["ndcg"] > late["ndcg"] and early["map"] > late["map"]


def test_more_favourites_than_places_can_still_score_one():
    result = one_user([0, 1], relevant=[0, 1, 2, 3], k=2)
    assert result["ndcg"] == pytest.approx(1) and result["map"] == pytest.approx(1)
    assert result["recall"] == pytest.approx(0.5)


def test_users_without_hidden_favourites_are_refused():
    with pytest.raises(ValueError, match="at least one relevant"):
        one_user([0, 1], relevant=[], k=2)


def test_known_favourites_are_never_ranked():
    scores, seen = np.array([[0.9, 0.8, 0.1, 0.5]]), np.array([[True, False, False, False]])
    assert rank_unseen(scores, seen, 3).tolist() == [[1, 3, 2]]


def test_top_k_and_coverage():
    ranked = top_k(np.array([[1, 5, 3, 0], [0, 9, 8, 1]]), 2)
    assert ranked.tolist() == [[1, 2], [1, 2]]
    assert coverage(ranked, 2, n_items=4) == 0.5


def test_confidence_interval_contains_the_mean():
    differences = np.random.default_rng(0).normal(0.5, 1, 500)
    low, high = confidence_interval(differences, seed=1)
    assert low < differences.mean() < high and 0.1 < high - low < 0.25


def test_related_talks_ignore_unknown_ids():
    import pandas as pd
    clean = pd.DataFrame({"talk_id": [5, 7, 9], "related_ids": ["7|999", "", "5|9"]})
    assert related_talk_matrix(clean).tolist() == [
        [False, True, False], [False, False, False], [True, False, False]]
