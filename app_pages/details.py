"""One talk: its facts, similar talks and more from the speaker. The URL says which: ?talk=66"""

import streamlit as st

from app_pages import common

engine = common.get_engine()
catalog = engine.catalog
names = dict(zip(catalog["talk_id"], catalog["title"] + " — " + catalog["speaker"]))


def open_talk(talk_id):
    st.query_params["talk"] = str(talk_id)


def picked():
    if st.session_state.picked is not None:
        open_talk(st.session_state.picked)


def short_list(talks, key):
    for talk in talks.itertuples():
        with st.container(border=True):
            st.markdown(f"**{common.safe(talk.title)}**")
            st.caption(common.facts(talk))
            st.button("Details", key=f"{key}-{talk.talk_id}", on_click=open_talk,
                      args=(talk.talk_id,))


st.title("Talk details")
asked = st.query_params.get("talk", "")
talk_id = int(asked) if asked.isascii() and asked.isdigit() else None
if talk_id not in engine.position:
    talk_id = None
    if asked:
        st.warning(f"There is no talk with the ID “{common.safe(asked[:30])}”. "
                   "Please choose one below.")
st.session_state.picked = talk_id
st.selectbox("Choose a talk", list(names), key="picked", format_func=names.get, index=None,
             placeholder="Type a title or speaker", on_change=picked)
if talk_id is None:
    st.stop()

talk = next(catalog.iloc[[engine.position[talk_id]]].itertuples())
st.header(common.safe(talk.title))
st.caption(f"{common.facts(talk)} · {common.safe(talk.event)}")
st.write(common.safe(talk.description))
st.markdown(common.topic_badges(talk, 40))
common.talk_buttons(talk, "details", details=False)

favourited = int(engine.user_item[:, engine.position[talk_id]].sum())
left, right = st.columns(2, gap="large")
with left:
    st.subheader("Similar in content")
    short_list(engine.recommend(liked=[talk_id], engine="content", n=5).talks, "similar")
with right:
    st.subheader("Liked by the same people")
    if favourited:
        st.caption(f"{favourited:,} TED users in our data favourited this talk.")
        short_list(engine.recommend(liked=[talk_id], engine="collaborative", n=5).talks, "users")
    else:
        st.info("Our user data ends in September 2012 and has no favourites for this talk.")

others = catalog[(catalog["speaker"] == talk.speaker) & (catalog["talk_id"] != talk_id)]
if len(others):
    st.subheader(f"More from {common.safe(talk.speaker)}")
    short_list(others.sort_values("views", ascending=False).head(5), "speaker")
