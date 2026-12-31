"""Pieces that several pages share: the engine, the user's profile, talk cards and charts."""

import re

import altair as alt
import streamlit as st

from tedrec.hybrid import Recommender

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b5b5b5"
EXAMPLE_LIKES = [66, 229]     # Do schools kill creativity? / My stroke of insight


# ---- the engine -----------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the trained models...")
def load_engine():
    return Recommender.load()


def get_engine():
    """The trained models, loaded once. Without them, explain what to do and stop."""
    try:
        return load_engine()
    except FileNotFoundError:
        st.error("The trained models were not found, so the app cannot recommend anything yet.")
        st.markdown("Run these two commands in the project folder, then reload this page:")
        st.code("python prepare_data.py\npython train.py", language="powershell")
        st.stop()


# ---- the user's profile ---------------------------------------------------------

def start_profile():
    for key, empty in (("liked", []), ("topics", []), ("interests", ""), ("hidden", [])):
        st.session_state.setdefault(key, empty)


def toggle_like(talk_id):
    liked = st.session_state.liked
    st.session_state.liked = ([t for t in liked if t != talk_id] if talk_id in liked
                              else liked + [talk_id])


def hide(talk_id):
    st.session_state.hidden = st.session_state.hidden + [talk_id]


def use_example():
    st.session_state.liked = list(EXAMPLE_LIKES)


def clear_profile():
    st.session_state.update(liked=[], topics=[], interests="", hidden=[])


def profile():
    """The user's input, in the form that `Recommender.recommend` expects."""
    state = st.session_state
    return dict(liked=state.liked, topics=state.topics, text=state.interests,
                hidden=[t for t in state.hidden if t not in state.liked])


def filters():
    low, high = st.session_state.years
    return dict(n=st.session_state.how_many, max_minutes=st.session_state.max_minutes,
                years=(low, high))


# ---- showing talks --------------------------------------------------------------

def safe(text):
    """Stop Streamlit from reading $, [ ] or : inside a title as formatting."""
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|~$:])", r"\\\1", str(text))


def facts(talk):
    parts = [safe(talk.speaker), str(talk.year), f"{talk.minutes:.0f} min"]
    if talk.views > 0:
        parts.append(f"{talk.views / 1e6:.1f}M views" if talk.views >= 1e6
                     else f"{talk.views:,} views")
    return " · ".join(parts)


def topic_badges(talk, limit):
    topics = [t for t in talk.topics.split("|") if t]
    shown = " ".join(f":gray-badge[{safe(t)}]" for t in topics[:limit])
    more = f" +{len(topics) - limit} more" if len(topics) > limit else ""
    return shown + more


def talk_buttons(talk, key, details=True, can_hide=False):
    with st.container(horizontal=True):
        liked = talk.talk_id in st.session_state.liked
        st.button("Liked" if liked else "Like", key=f"like-{key}-{talk.talk_id}",
                  icon=":material/favorite:", type="primary" if liked else "secondary",
                  on_click=toggle_like, args=(talk.talk_id,))
        if details and st.button("Details", key=f"open-{key}-{talk.talk_id}",
                                 icon=":material/info:"):
            st.switch_page("app_pages/details.py", query_params={"talk": str(talk.talk_id)})
        st.link_button("Watch on TED.com", talk.url, icon=":material/play_circle:")
        if can_hide:
            st.button("Not for me", key=f"hide-{key}-{talk.talk_id}", type="tertiary",
                      on_click=hide, args=(talk.talk_id,))


def talk_card(talk, key, rank=None, engine=None):
    """One talk. With `engine`, also its score and the reasons for recommending it."""
    scored = engine in ("hybrid", "content", "collaborative")
    with st.container(border=True):
        with st.container(horizontal=True, wrap=False):
            with st.container():
                st.markdown(f"#### {f'{rank}. ' if rank else ''}{safe(talk.title)}")
                st.caption(facts(talk))
            if scored:
                detail = (f"Content {talk.content_score:.2f}, collaborative "
                          f"{talk.collaborative_score:.2f}. " if engine == "hybrid" else "")
                st.metric("Score", f"{talk.score:.2f}", width="content",
                          help=detail + "1.00 is the highest possible score. It is not a "
                                        "probability.")
        if engine:
            for reason in talk.reasons:
                st.markdown(f":material/lightbulb: {safe(reason)}")
            if engine == "hybrid" and talk.borrowed:
                st.caption("New to our user data: its collaborative score is estimated from "
                           "similar talks.")
        st.write(safe(talk.description))
        st.markdown(topic_badges(talk, 6))
        talk_buttons(talk, key, can_hide=bool(engine))


# ---- charts ---------------------------------------------------------------------

def bar_chart(table, label, value, highlight=None, number=".3f", title=""):
    """Horizontal bars with the value written next to each bar."""
    order = table[label].tolist()
    colour = (alt.condition(alt.datum[label] == highlight, alt.value(BLUE), alt.value(GREY))
              if highlight else alt.value(BLUE))
    tooltip = [alt.Tooltip(f"{label}:N", title=" "), alt.Tooltip(f"{value}:Q", format=number,
                                                                  title=title or value)]
    base = alt.Chart(table).encode(
        y=alt.Y(f"{label}:N", sort=order, title=None,
                axis=alt.Axis(labelLimit=240, ticks=False, domain=False)),
        x=alt.X(f"{value}:Q", title=None, axis=None,
                scale=alt.Scale(domain=[0, float(table[value].max()) * 1.15 or 1])),
        tooltip=tooltip)
    bars = base.mark_bar(height=18, cornerRadiusEnd=4).encode(color=colour)
    text = base.mark_text(align="left", dx=5).encode(text=alt.Text(f"{value}:Q", format=number))
    return (bars + text).properties(height=32 * len(table) + 10)
