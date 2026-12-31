"""Module 1: loading the files, matching talks and building the favourites table."""

import pandas as pd
import pytest

from tedrec import config
from tedrec.data_collection import build_favourites, download_user_data, load_talks, match_talks

WHALES = "whales sing long songs across the deep blue ocean every single winter night " * 3
ROBOTS = "robots learn to walk by falling over thousands of times inside simulated worlds " * 3
TALKS = pd.DataFrame({
    "talk_id": [1, 2, 3, 4],
    "title": ["The songs of whales", "Robots that learn", "Violin duet", "Dancing with light"],
    "speaker_1": ["Ann", "Bob", "Cat", "Dan"],
    "transcript": [WHALES, ROBOTS, "(Music) (Applause)", "(Music) (Applause)"],
})
OLD = pd.DataFrame({
    "old_title": ["Ann on whales", "Dan: Light dance", "Eve: Volcanoes", "Zed plays drums"],
    "old_speaker": ["Ann", "Dan", "Eve", "Zed"],
    "transcript": [WHALES, "(Music) (Applause)",
                   "volcanoes erupt molten lava and ash clouds over sleeping villages " * 3,
                   "(Music)"],
})


def test_renamed_talk_is_found_by_transcript():
    row = match_talks(OLD, TALKS).iloc[0]
    assert (row["talk_id"], row["method"]) == (1, "transcript")
    assert row["similarity"] > 0.99 and row["runner_up"] < 0.7


def test_performance_without_speech_is_matched_by_speaker():
    """Regression: 'Dancing with light' used to be matched to the violin duet."""
    row = match_talks(OLD, TALKS).iloc[1]
    assert (row["talk_id"], row["title"], row["method"]) == (4, "Dancing with light", "speaker")


def test_unknown_talks_are_not_forced_onto_a_match():
    rows = match_talks(OLD, TALKS).iloc[2:]
    assert rows["talk_id"].isna().all() and (rows["method"] == "not matched").all()


def test_build_favourites_removes_repeats_and_unmatched_talks():
    users = [
        {"user_id": "hash-b", "favorites": ["Ann on whales", "Ann on whales", "Dan: Light dance"]},
        {"user_id": "hash-a", "favorites": ["Eve: Volcanoes"]},
        {"user_id": "hash-c", "favorites": ["Ann on whales"]},
        {"user_id": "hash-d", "favorites": []},
    ]
    favourites, funnel = build_favourites(users, match_talks(OLD, TALKS))
    assert list(favourites.itertuples(index=False, name=None)) == [(0, 1), (0, 4), (1, 1)]
    assert funnel["favourites"].tolist() == [5, 4, 3]
    assert funnel["users"].tolist() == [3, 3, 2]


def test_missing_catalogue_gives_a_helpful_message(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TALKS_CSV", tmp_path / "ted_talks_en.csv")
    with pytest.raises(FileNotFoundError, match="Kaggle"):
        load_talks()


def test_wrong_catalogue_file_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "ted_talks_en.csv"
    path.write_text("talk_id,title\n1,Whales\n")
    monkeypatch.setattr(config, "TALKS_CSV", path)
    with pytest.raises(ValueError, match="transcript"):
        load_talks()


def test_damaged_download_is_removed(tmp_path, monkeypatch):
    archive = tmp_path / "ted_dataset.tar.gz"
    archive.write_bytes(b"not a real archive")
    monkeypatch.setattr(config, "USER_DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="damaged"):
        download_user_data()
    assert not archive.exists()
