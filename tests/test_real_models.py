"""Checks on the trained models. Skipped until train.py has been run."""

import pytest

from tedrec import config
from tedrec.hybrid import ENGINES, Recommender

pytestmark = pytest.mark.skipif(
    not (config.MODELS_DIR / "borrowing.npz").exists(), reason="run train.py first")
SCHOOLS = 66   # "Do schools kill creativity?"


@pytest.fixture(scope="module")
def engine():
    return Recommender.load()


def test_saved_models_fit_together(engine):
    talks = len(engine.catalog)
    assert talks == 4005 and engine.has_data.sum() == 1199
    assert engine.content.similarity.shape == (talks, talks)
    assert engine.als.item_factors.shape == (talks, config.ALS["factors"])
    assert engine.borrowing.shape == (talks, talks)


@pytest.mark.parametrize("name", ENGINES)
def test_every_engine_finds_the_follow_up_talk(engine, name):
    result = engine.recommend(liked=[SCHOOLS], engine=name)
    assert result.engine == name and len(result.talks) == 10
    assert result.talks["title"].iat[0] == "Bring on the learning revolution!"
    assert SCHOOLS not in result.talks["talk_id"].tolist()


def test_hybrid_mixes_old_and_new_talks(engine):
    talks = engine.recommend(liked=[SCHOOLS, 1, 229]).talks
    assert 0 < talks["borrowed"].mean() < 1


def test_every_recommendation_from_words_has_a_reason(engine):
    talks = engine.recommend(text="how to sleep better").talks
    assert talks["reasons"].str.len().min() >= 1
