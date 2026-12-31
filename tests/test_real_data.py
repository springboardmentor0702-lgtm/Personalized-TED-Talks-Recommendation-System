"""Checks on the real output of prepare_data.py. Skipped until that has been run."""

import pandas as pd
import pytest

from tedrec import config
from tedrec.preprocessing import PROGRAMME_TAGS, load_processed

pytestmark = pytest.mark.skipif(
    not (config.PROCESSED_DIR / "favourites.csv").exists(), reason="run prepare_data.py first")


@pytest.fixture(scope="module")
def data():
    matches = pd.read_csv(config.PROCESSED_DIR / "talk_matching.csv")
    return (*load_processed(), matches)


def test_catalogue_is_complete(data):
    clean, _, _ = data
    assert len(clean) == 4005
    assert clean["talk_id"].is_unique
    for column in ("title", "speaker", "url", "clean_summary"):
        assert (clean[column] != "").all(), column
    assert clean["minutes"].gt(0).all() and clean["year"].between(2006, 2020).all()


def test_programme_tags_are_gone(data):
    topics = set(data[0]["topics"].str.split("|").explode())
    assert not topics & PROGRAMME_TAGS


def test_favourites_are_valid(data):
    clean, favourites, _ = data
    assert not favourites.duplicated().any()
    assert favourites["talk_id"].isin(clean["talk_id"]).all()
    assert favourites["user"].nunique() == favourites["user"].max() + 1   # 0, 1, 2 ... no gaps
    assert list(favourites.columns) == ["user", "talk_id"]                # no original user hash


def test_matching_is_one_to_one_and_confident(data):
    matches = data[2]
    found = matches.dropna(subset=["talk_id"])
    assert len(found) == 1199 and found["talk_id"].is_unique
    by_transcript = found[found["method"] == "transcript"]
    assert by_transcript["similarity"].min() >= config.MATCH_THRESHOLD
    assert (by_transcript["similarity"] - by_transcript["runner_up"]).min() > 0.1


@pytest.mark.parametrize("old, new", [
    ("Ken Robinson says schools kill creativity", "Do schools kill creativity?"),
    ("Quixotic Fusion: Dancing with light", "Dancing with light"),
    ("Kenichi Ebina's magic moves", "My magic moves"),
])
def test_known_talks_are_matched_correctly(data, old, new):
    matches = data[2]
    assert matches.loc[matches["old_title"].str.strip() == old, "title"].item() == new


def test_matching_chart_counts_every_talk(data, tmp_path, monkeypatch):
    """Regression: perfect matches used to fall off the edge of the chart."""
    from tedrec import charts
    drawn = []
    monkeypatch.setattr(charts, "save", lambda figure, path: drawn.append(figure))
    charts.matching_confidence(data[2], tmp_path / "chart.png")
    assert sum(bar.get_height() for bar in drawn[0].axes[0].patches) == len(data[2])
    charts.plt.close(drawn[0])
