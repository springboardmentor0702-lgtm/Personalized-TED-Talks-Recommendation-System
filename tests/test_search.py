"""Module 6: the search page's search function."""

import pandas as pd
import pytest

from tedrec.search import search

CATALOG = pd.DataFrame({
    "title": ["Robots at work", "The air we breathe", "Dance", "My robot friend"],
    "speaker": ["Ann Lee", "Bob Ray", "Beyoncé Diaz", "Cy Young"],
    "topics": ["technology|ai", "climate", "music|dance", "technology"],
    "description": ["Factories.", "Clean air for all.", "Robots that dance.", "A story."],
    "views": [10, 40, 30, 20], "year": [2010, 2012, 2014, 2016], "minutes": [5.0, 9.0, 3.0, 18.0],
})


def titles(**query):
    return search(CATALOG, **query)["title"].tolist()


def test_titles_count_more_than_descriptions_and_word_beginnings_match():
    assert titles(query="robot") == ["My robot friend", "Robots at work", "Dance"]


def test_short_words_must_match_completely():
    assert titles(query="AI") == ["Robots at work"]          # not "air"


def test_every_word_must_be_found_and_accents_do_not_matter():
    assert titles(query="beyonce dance") == ["Dance"]
    assert titles(query="beyonce climate") == []


def test_filters_and_order():
    assert titles(topics=["technology"], order="Newest") == ["My robot friend", "Robots at work"]
    assert titles(max_minutes=9, years=(2011, 2020), order="Shortest") == [
        "Dance", "The air we breathe"]
    assert titles()[0] == "The air we breathe"               # no query: most viewed first


@pytest.mark.parametrize("query", ["???", "(", "[a-z", "\\", "$1.00 *"])
def test_strange_input_does_not_crash(query):
    assert titles(query=query) == []
