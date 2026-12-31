"""Module 2: cleaning text and building the clean talk table."""

import pandas as pd
import pytest

from tedrec import config
from tedrec.preprocessing import clean_text, interest_topics, load_processed, parse_list, preprocess


@pytest.mark.parametrize("cell, expected", [
    ("['science', 'health']", ["science", "health"]),
    ("{0: ['author; activist'], 1: ['designer']}", ["author", "activist", "designer"]),
    ("{0: 'Al Gore'}", ["Al Gore"]),
    ("[]", []),
    ("", []),
    ("not a list", []),
    (float("nan"), []),
])
def test_parse_list_reads_every_cell_format(cell, expected):
    assert parse_list(cell) == expected


@pytest.mark.parametrize("raw, expected", [
    ("The BRAIN, the brain!", "brain brain"),                       # case and punctuation
    ("(Laughter) Robots learn (Applause)", "robots learn"),         # stage directions
    ("It's a whale's song", "whale song"),                          # apostrophes
    ("Don\u2019t panic", "panic"),                                  # curly apostrophe
    ("Beyonc\u00e9 sings", "beyonce sings"),                        # accents
    ("In 2012 3d printing grew 50 percent", "3d printing grew percent"),  # pure numbers go
    ("See https://ted.com/talks now", ""),                          # links and stop words
    ("(Music) (Applause)", ""),
    (None, ""),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_programme_names_are_not_topics():
    assert interest_topics("['TEDx', 'Science', 'TED-Ed', 'animation']") == ["science", "animation"]


def raw_talks():
    return pd.DataFrame({
        "talk_id": [10, 10, 20],
        "title": [" Whales ", "Whales again", "Robots"],
        "speaker_1": ["Ann", "Ann", None],
        "topics": ["['ocean', 'TEDx']", "['ocean']", "['robots']"],
        "description": ["Life in the sea.", "x", None],
        "transcript": ["Whales sing songs.", "x", "(Music)"],
        "url": ["u1", "u1", "u2"],
        "views": [5, 5, 7],
        "duration": [90, 90, 600],
        "published_date": ["2010-05-01", "2010-05-01", "not a date"],
        "event": ["TED2010", "TED2010", "TED2011"],
        "related_talks": ["{20: 'Robots', 99: 'Unknown'}", "{}", "{10: 'Whales'}"],
    })


def test_preprocess_keeps_one_clean_row_per_talk():
    clean = preprocess(raw_talks())
    assert clean["talk_id"].tolist() == [10, 20]          # the repeated ID is gone
    first, second = clean.iloc[0], clean.iloc[1]
    assert first["title"] == "Whales"
    assert first["topics"] == "ocean"
    assert first["related_ids"] == "20|99"
    assert first["minutes"] == 1.5 and first["year"] == 2010
    assert first["clean_transcript"] == "whales sing songs" and first["transcript_words"] == 3


def test_preprocess_survives_missing_values():
    talk = preprocess(raw_talks()).iloc[1]
    assert talk["speaker"] == "Unknown speaker"
    assert talk["description"] == "" and talk["clean_summary"] == "robots"
    assert talk["clean_transcript"] == "" and talk["transcript_words"] == 0
    assert pd.isna(talk["year"])


def test_missing_processed_data_gives_a_helpful_message(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="python prepare_data.py"):
        load_processed()
