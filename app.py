"""Module 6: the Streamlit app.   Start it with: streamlit run app.py

This file loads the trained models, draws the profile sidebar and opens the chosen page.
The pages are in app_pages/. All recommendations come from tedrec/hybrid.py.
"""

import tedrec  # noqa: F401  (first, see tedrec/__init__.py)
import streamlit as st

from app_pages import common

st.set_page_config(page_title="TED Talk Recommender", page_icon=":material/explore:",
                   layout="wide")

page = st.navigation({
    "": [st.Page("app_pages/home.py", title="Home", icon=":material/home:", default=True),
         st.Page("app_pages/search.py", title="Search", icon=":material/search:")],
    "Recommendations": [
        st.Page("app_pages/hybrid.py", title="Hybrid", icon=":material/join:"),
        st.Page("app_pages/content.py", title="Content-based", icon=":material/article:"),
        st.Page("app_pages/collaborative.py", title="Collaborative", icon=":material/group:")],
    "Look closer": [
        st.Page("app_pages/details.py", title="Talk details", icon=":material/info:"),
        st.Page("app_pages/explain.py", title="Why this talk?", icon=":material/lightbulb:"),
        st.Page("app_pages/results.py", title="Evaluation", icon=":material/bar_chart:")],
}, position="top")

engine = common.get_engine()
common.start_profile()
catalog = engine.catalog
names = dict(zip(catalog["talk_id"], catalog["title"] + " — " + catalog["speaker"]))

with st.sidebar:
    st.header("Your profile")
    st.multiselect("Talks you like", list(names), key="liked", persist_state="session",
                   format_func=names.get, placeholder="Type a title or speaker")
    st.multiselect("Topics you like", engine.content.tag_encoder.classes_.tolist(),
                   key="topics", persist_state="session", placeholder="Choose topics")
    st.text_area("Your interests in your own words", key="interests", persist_state="session",
                 max_chars=300, height=80,
                 placeholder="For example: how the brain learns languages")
    with st.container(horizontal=True):
        st.button("Try an example", on_click=common.use_example)
        st.button("Clear", on_click=common.clear_profile)
    if st.session_state.hidden:
        st.caption(f"{len(st.session_state.hidden)} talks hidden with “Not for me”. "
                   "“Clear” brings them back.")

    st.header("Filters")
    first, last = int(catalog["year"].min()), int(catalog["year"].max())
    longest = int(catalog["minutes"].max()) + 1
    st.slider("Number of recommendations", 3, 20, 10, key="how_many", persist_state="session")
    st.slider("Longest talk (minutes)", 1, longest, longest, key="max_minutes",
              persist_state="session")
    st.slider("Years", first, last, (first, last), key="years", persist_state="session")

page.run()
