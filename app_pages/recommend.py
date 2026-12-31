"""The recommendation list. The three engine pages differ only in the engine they use."""

import streamlit as st

from app_pages import common

TEXT = {
    "hybrid": ("Recommended for you",
               "A blend of what a talk is about and what people with similar taste liked."),
    "content": ("Content-based recommendations",
                "Talks about the same subject as your likes, topics and words."),
    "collaborative": ("Collaborative recommendations",
                      "Talks that TED users with similar favourites liked. This engine uses only "
                      "the talks you like, not your topics or words, and it only knows talks "
                      "from before September 2012."),
}


def show(name):
    engine = common.get_engine()
    title, description = TEXT[name]
    st.title(title)
    st.write(description)

    alpha = None
    if name == "hybrid":
        alpha = st.slider(
            "Weight of similar users", 0.0, 1.0, float(engine.alpha), 0.1, key="alpha",
            persist_state="session",
            help="0 uses only what talks are about, 1 only what similar users liked. "
                 f"{engine.alpha} was chosen by testing on real users.")
    result = engine.recommend(engine=name, alpha=alpha, **common.profile(), **common.filters())
    if result.note:
        st.info(result.note)
    if not st.session_state.liked:
        st.button("Try it with two popular talks", on_click=common.use_example)
    for rank, talk in enumerate(result.talks.itertuples(), start=1):
        common.talk_card(talk, name, rank=rank, engine=result.engine)
