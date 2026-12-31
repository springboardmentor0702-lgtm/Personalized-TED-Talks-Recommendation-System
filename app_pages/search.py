"""Search the catalogue, and like talks to build a profile."""

import streamlit as st

from app_pages import common
from tedrec.search import ORDERS, search

STEP = 10
engine = common.get_engine()
catalog = engine.catalog

st.title("Search TED Talks")
query = st.text_input("Title, speaker, topic or description", max_chars=100, key="query",
                      placeholder="For example: artificial intelligence")
left, middle, right = st.columns(3)
topics = left.multiselect("Topics", engine.content.tag_encoder.classes_.tolist(),
                          key="search_topics", placeholder="All topics")
longest = int(catalog["minutes"].max()) + 1
minutes = middle.slider("Longest talk (minutes)", 1, longest, longest, key="search_minutes")
order = right.selectbox("Sort by", list(ORDERS), key="search_order")

found = search(catalog, query, topics, max_minutes=minutes, order=order)
if len(found):
    st.write(f"**{len(found):,}** talks found")
elif query.strip():
    ideas = engine.recommend(text=query, engine="content", n=STEP, max_minutes=minutes)
    if ideas.engine == "content" and not topics:
        st.info("No title, speaker, topic or description contains all of these words. "
                "These talks are the closest match to what is said in them.")
        found = ideas.talks
if not len(found):
    st.warning("No talk found. Check the spelling, use fewer words, or remove a filter.")

# Start again at the first ten talks whenever the search changes.
asked = (query, tuple(topics), minutes, order)
if st.session_state.get("last_search") != asked:
    st.session_state.update(last_search=asked, shown=STEP)
for talk in found.head(st.session_state.shown).itertuples():
    common.talk_card(talk, "search")


def show_more():
    st.session_state.shown += STEP


if len(found) > st.session_state.shown:
    st.button("Show more", on_click=show_more)
