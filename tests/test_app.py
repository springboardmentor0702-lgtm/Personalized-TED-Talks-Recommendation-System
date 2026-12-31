"""Module 6: the whole app, run without a browser on the tiny catalogue from conftest.py."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app_pages import common
from tedrec import config
from tedrec.hybrid import Recommender

APP = str(Path(__file__).parent.parent / "app.py")
PAGES = ["home", "search", "hybrid", "content", "collaborative", "details", "explain", "results"]


@pytest.fixture
def app(engine, monkeypatch):
    monkeypatch.setattr(Recommender, "load", lambda: engine)
    monkeypatch.setattr(common, "EXAMPLE_LIKES", [1, 4])
    st.cache_resource.clear()
    yield AppTest.from_file(APP, default_timeout=30).run()
    st.cache_resource.clear()


def press(app, label, number=0):
    [button for button in app.button if button.label == label][number].click().run()
    assert not app.exception


def go(app, page):
    app.switch_page(f"app_pages/{page}.py").run()
    assert not app.exception
    return app


def text(app):
    return "\n".join(str(e.value) for kind in ("title", "header", "subheader", "markdown", "info",
                                               "warning", "error", "caption") for e in app.get(kind))


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("liked", [[], [1], [3], [1, 2, 3, 4, 5, 6]],
                         ids=["nothing", "one", "new talk", "everything"])
def test_every_page_opens_with_every_kind_of_profile(app, page, liked):
    app.session_state["liked"] = liked
    go(app, page)
    assert app.title


def test_profile_survives_buttons_that_open_another_page(app):
    """Regression: Streamlit forgot the profile when a button inside a page changed the page."""
    press(app, "Try an example")
    app.multiselect(key="topics").select("ocean").run()
    app.slider(key="how_many").set_value(4).run()
    press(app, "Get recommendations")
    assert app.title[0].value == "Recommended for you"
    assert app.session_state["liked"] == [1, 4] and app.session_state["topics"] == ["ocean"]
    assert app.session_state["how_many"] == 4


def test_explanation_uses_the_weight_chosen_on_the_hybrid_page(app):
    """Regression: the explanation page went back to the default weight."""
    app.session_state["liked"] = [1]
    go(app, "hybrid").slider(key="alpha").set_value(0.2).run()
    go(app, "explain")
    weights = app.dataframe[0].value["Weight"].tolist()
    assert weights == pytest.approx([0.8, 0.2])


def test_like_hide_and_clear(app):
    app.session_state["liked"] = [1]
    go(app, "hybrid")
    first = app.button[[b.label for b in app.button].index("Not for me")].key.split("-")[-1]
    press(app, "Not for me")
    assert app.session_state["hidden"] == [int(first)]
    assert not any(b.key == f"like-hybrid-{first}" for b in app.button)
    press(app, "Like")
    assert len(app.session_state["liked"]) == 2
    press(app, "Clear")
    assert app.session_state["liked"] == [] and app.session_state["hidden"] == []


@pytest.mark.parametrize("bad", ["999", "abc", "-1", "1.5", "²", "1; drop table"])
def test_unknown_talk_in_the_address_gets_a_message(app, bad):
    app.query_params["talk"] = bad
    go(app, "details")
    assert "There is no talk with the ID" in app.warning[0].value


def test_details_of_a_talk(app):
    app.query_params["talk"] = "2"
    go(app, "details")
    assert app.main.header[0].value == "Whale travel"
    assert "4 TED users in our data favourited this talk" in text(app)
    assert "More from Ann" in text(app)


def test_search_finds_talks_and_explains_an_empty_result(app):
    go(app, "search").text_input(key="query").input("robot").run()
    assert "**3** talks found" in text(app)
    app.text_input(key="query").input("fingers").run()       # only in a transcript
    assert "closest match to what is said" in text(app) and "Robot hands" in text(app)
    app.text_input(key="query").input("zzzz").run()
    assert "No talk found" in app.warning[0].value


def test_special_characters_are_shown_as_text(app):
    app.query_params["talk"] = "5"
    go(app, "details")
    assert r"\$5 cups" in text(app)


def test_filters_that_no_talk_fits_give_advice(app):
    app.session_state["liked"] = [1]
    app.slider(key="max_minutes").set_value(1).run()
    go(app, "hybrid")
    assert "No talk fits these filters" in app.info[0].value


def test_missing_models_explain_what_to_run(monkeypatch, tmp_path):
    monkeypatch.setattr(Recommender.load.__func__, "__defaults__", (tmp_path,))
    st.cache_resource.clear()
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception and "models were not found" in app.error[0].value
    assert "python train.py" in app.code[0].value


def test_missing_evaluation_results_explain_what_to_run(app, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)
    go(app, "results")
    assert "python evaluate.py" in app.code[0].value
