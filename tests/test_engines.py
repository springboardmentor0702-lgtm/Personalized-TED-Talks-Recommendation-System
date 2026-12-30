"""Module 4: the three engines, on a tiny catalogue where the right answers are known.

Talks 1-3 are about whales and 4-6 about robots. Users who like whale talk 1 also like
robot talk 4, so only collaborative filtering can discover that link. Talk 3 (whales) and
talk 6 (robots) are new: nobody has favourited them yet.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from tedrec import config, features
from tedrec.collaborative import ALS, ItemKNN, borrowing_matrix, fill_cold_scores
from tedrec.content_based import ContentBased, similarity_matrix
from tedrec.hybrid import Recommender, UnknownTalkError

WHALE, ROBOT = "whales sing ocean songs deep water", "robots walk metal legs motor control"
CLEAN = pd.DataFrame({
    "talk_id": [1, 2, 3, 4, 5, 6],
    "title": ["Whale songs", "Whale travel", "Whale sleep", "Robot legs", "Robot hands", "Robot eyes"],
    "topics": ["ocean", "ocean", "ocean", "robots", "robots", "robots"],
    "clean_summary": ["whales sing", "whales travel", "whales sleep",
                      "robots walk", "robots grab", "robots see"],
    "clean_transcript": [WHALE + " choir", WHALE + " migration", WHALE + " night",
                         ROBOT + " stairs", ROBOT + " fingers", ROBOT + " camera"],
    "views": [10, 20, 30, 40, 50, 60],
    "minutes": [5.0, 10.0, 15.0, 5.0, 10.0, 15.0],
    "year": [2008, 2009, 2019, 2008, 2009, 2019],
})
LIKES = [(u, t) for u in range(8) for t in (1, 4)] + [(u, t) for u in range(8, 12) for t in (2, 5)]


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setitem(config.TFIDF, "min_df", 1)
    monkeypatch.setitem(config.TFIDF, "max_df", 1.0)
    vectorizer = features.fit_tfidf(CLEAN)
    transcript = vectorizer.transform(CLEAN["clean_transcript"])
    summary = vectorizer.transform(CLEAN["clean_summary"])
    encoder, idf, tags = features.fit_tags(CLEAN)
    similarity = similarity_matrix(
        features.combine(transcript, summary, tags, config.CONTENT_WEIGHTS))
    user_item = features.user_item_matrix(pd.DataFrame(LIKES, columns=["user", "talk_id"]), CLEAN)
    als = ALS(factors=4, reg=0.1, alpha=10, iterations=10).fit(user_item)
    has_data = np.asarray(user_item.sum(axis=0)).ravel() > 0
    return Recommender(
        CLEAN, ContentBased(similarity, transcript, summary, tags, vectorizer, encoder, idf),
        als, user_item, borrowing_matrix(similarity, has_data, 1), alpha=0.5)


def ids(result):
    return result.talks["talk_id"].tolist()


# ---- each engine alone ----------------------------------------------------------

def test_content_engine_finds_the_same_subject(engine):
    result = engine.recommend(liked=[1], engine="content", n=2)
    assert result.engine == "content" and set(ids(result)) == {2, 3}


def test_content_engine_understands_topics_and_free_text(engine):
    assert set(ids(engine.recommend(topics=["robots"], engine="content", n=3))) == {4, 5, 6}
    assert ids(engine.recommend(text="The migration of WHALES!", engine="content", n=1)) == [2]


def test_collaborative_engine_follows_people_not_subjects(engine):
    result = engine.recommend(liked=[1], engine="collaborative")
    assert result.engine == "collaborative" and ids(result)[0] == 4


def test_collaborative_engine_only_ranks_talks_with_user_data(engine):
    assert set(ids(engine.recommend(liked=[1], engine="collaborative"))) == {2, 4, 5}


def test_hybrid_score_is_the_weighted_sum(engine):
    talks = engine.recommend(liked=[1], alpha=0.3).talks
    expected = 0.3 * talks["collaborative_score"] + 0.7 * talks["content_score"]
    np.testing.assert_allclose(talks["score"], expected)
    assert talks["score"].is_monotonic_decreasing and talks["score"].between(0, 1).all()


def test_hybrid_with_alpha_zero_equals_the_content_engine(engine):
    assert ids(engine.recommend(liked=[1], alpha=0)) == ids(engine.recommend(liked=[1], engine="content"))


# ---- cold start and missing information -----------------------------------------

def test_hybrid_can_recommend_a_new_talk(engine):
    talks = engine.recommend(liked=[1]).talks.set_index("talk_id")
    assert talks.loc[[3, 6], "borrowed"].all() and not talks.loc[[2, 4, 5], "borrowed"].any()
    assert talks.loc[6, "collaborative_score"] > 0      # borrowed from the robot talks


def test_user_without_likes_gets_content_only(engine):
    result = engine.recommend(topics=["ocean"])
    assert result.engine == "content" and "like a talk" in result.note
    assert set(ids(result)[:3]) == {1, 2, 3}


def test_likes_without_user_data_fall_back_to_content(engine):
    result = engine.recommend(liked=[3])
    assert result.engine == "content" and "no user data" in result.note
    alone = engine.recommend(liked=[3], engine="collaborative")
    assert alone.talks.empty and "at least one liked talk" in alone.note


def test_unknown_user_gets_the_most_viewed_talks(engine):
    result = engine.recommend(n=3)
    assert result.engine == "popular" and ids(result) == [6, 5, 4]


def test_words_nobody_uses_fall_back_with_a_note(engine):
    result = engine.recommend(text="zzzz qqqq")
    assert result.engine == "popular" and "No talk matches your words" in result.note


# ---- invalid input and filters --------------------------------------------------

@pytest.mark.parametrize("request_, message", [
    (dict(liked=[999]), "Unknown talk ID: 999"),
    (dict(hidden=[999]), "Unknown talk ID: 999"),
    (dict(topics=["unicorns"]), "Unknown topic: unicorns"),
    (dict(liked=[1], engine="magic"), "engine must be"),
    (dict(liked=[1], n=0), "n must be"),
    (dict(liked=[1], alpha=1.5), "alpha must be"),
])
def test_invalid_input_is_explained(engine, request_, message):
    with pytest.raises(ValueError, match=message):
        engine.recommend(**request_)


def test_unknown_talk_has_its_own_error(engine):
    with pytest.raises(UnknownTalkError):
        engine.recommend(liked=[1, 999])


@pytest.mark.parametrize("name", ["hybrid", "content", "collaborative"])
def test_liked_and_hidden_talks_are_never_recommended(engine, name):
    assert not {1, 5} & set(ids(engine.recommend(liked=[1], hidden=[5], engine=name)))


def test_filters(engine):
    assert set(ids(engine.recommend(liked=[1], max_minutes=10))) == {2, 4, 5}
    assert set(ids(engine.recommend(liked=[1], years=(2019, 2020)))) == {3, 6}
    nothing = engine.recommend(liked=[1], max_minutes=1)
    assert nothing.talks.empty and "No talk fits" in nothing.note


def test_reasons_come_from_real_evidence(engine):
    talks = engine.recommend(liked=[1]).talks.set_index("talk_id")
    assert any("Similar to “Whale songs”" in r for r in talks.loc[2, "reasons"])
    assert "8 TED users favourited both this and “Whale songs”" in talks.loc[4, "reasons"]
    assert not any("Similar" in r for r in talks.loc[4, "reasons"])      # a robot talk is not similar


def test_free_text_gets_a_reason(engine):
    talks = engine.recommend(text="The migration of WHALES!", engine="content").talks
    assert "migration" in talks["reasons"].iat[0][0]


# ---- the mathematics ------------------------------------------------------------

def test_als_step_matches_the_textbook_formula():
    """(V'CV + reg I)^-1 V'Cr with C = 1 + alpha r, written out the slow way."""
    rng = np.random.default_rng(0)
    fixed = rng.normal(size=(6, 3)).astype(np.float32)
    ratings = np.array([[1, 0, 1, 0, 0, 1], [0, 0, 0, 0, 0, 0]], dtype=np.float32)
    als = ALS(factors=3, reg=2.0, alpha=5.0, iterations=1)
    solved = als._solve(fixed, sparse.csr_matrix(ratings))
    confidence = np.diag(1 + 5.0 * ratings[0])
    expected = np.linalg.solve(fixed.T @ confidence @ fixed + 2.0 * np.eye(3),
                               fixed.T @ confidence @ ratings[0])
    np.testing.assert_allclose(solved[0], expected, rtol=1e-3)
    assert not solved[1].any()                                    # no likes, no taste


def test_als_gives_the_same_result_every_time():
    matrix = sparse.random(30, 12, density=0.3, format="csr", random_state=1, dtype=np.float32)
    first, second = (ALS(4, 1.0, 5.0, 3).fit(matrix) for _ in range(2))
    np.testing.assert_array_equal(first.item_factors, second.item_factors)


def test_item_knn_prefers_talks_liked_by_the_same_people():
    matrix = sparse.csr_matrix(np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=np.float32))
    scores = ItemKNN(neighbours=3, shrink=0).fit(matrix).score(sparse.csr_matrix([[1.0, 0, 0]]))
    assert scores[0, 1] > scores[0, 2]


def test_borrowing_uses_the_closest_talks():
    similarity = np.array([[0, .1, .6], [.1, 0, .2], [.6, .2, 0]])
    has_data = np.array([True, True, False])
    borrowing = borrowing_matrix(similarity, has_data, neighbours=2).toarray()
    np.testing.assert_allclose(borrowing, [[1, 0, 0], [0, 1, 0], [.75, .25, 0]])
    filled = fill_cold_scores(np.array([[1.0, 0.2, 0.0]]), borrowing, has_data, stretch=False)
    np.testing.assert_allclose(filled, [[1.0, 0.2, 0.8]])


def test_stretch_gives_new_talks_the_same_spread():
    rng = np.random.default_rng(0)
    has_data = np.arange(60) < 30
    borrowing = borrowing_matrix(rng.random((60, 60)), has_data, 10)
    filled = fill_cold_scores(rng.random((2, 60)) * has_data, borrowing, has_data)
    np.testing.assert_allclose(filled[:, ~has_data].std(axis=1), filled[:, has_data].std(axis=1))
    np.testing.assert_allclose(filled[:, ~has_data].mean(axis=1), filled[:, has_data].mean(axis=1))
