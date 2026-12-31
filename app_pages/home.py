"""Home: what the app does, the catalogue in numbers, and where to start."""

import altair as alt
import streamlit as st

from app_pages import common

engine = common.get_engine()
catalog = engine.catalog

st.title("Find your next TED Talk")
st.write("Tell the app what you like in the sidebar: talks, topics, or a sentence in your own "
         "words. It ranks every other talk for you and says why.")
with st.container(horizontal=True):
    if st.button("Get recommendations", type="primary", icon=":material/join:"):
        st.switch_page("app_pages/hybrid.py")
    if st.button("Search talks", icon=":material/search:"):
        st.switch_page("app_pages/search.py")

topics = catalog["topics"].str.split("|").explode()
topics = topics[topics != ""]
with st.container(horizontal=True):
    st.metric("Talks", f"{len(catalog):,}", border=True)
    st.metric("Speakers", f"{catalog['speaker'].nunique():,}", border=True)
    st.metric("Topics", f"{topics.nunique():,}", border=True)
    st.metric("TED users", f"{engine.user_item.shape[0]:,}", border=True,
              help="Anonymous users of TED.com whose favourites the system learned from")
    st.metric("Their favourites", f"{int(engine.user_item.sum()):,}", border=True)

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Talks per year")
    years = catalog.groupby("year").size().reset_index(name="talks")
    st.altair_chart(alt.Chart(years).mark_bar(color=common.BLUE, cornerRadiusEnd=4).encode(
        x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("talks:Q", title=None, axis=alt.Axis(tickCount=5)),
        tooltip=[alt.Tooltip("year:O", title="Year"), alt.Tooltip("talks:Q", title="Talks")],
    ).properties(height=330))
    st.caption("The catalogue ends in early 2020.")
with right:
    st.subheader("Most common topics")
    top = topics.value_counts().head(10).rename_axis("topic").reset_index(name="talks")
    st.altair_chart(common.bar_chart(top, "topic", "talks", number=",", title="Talks"))

st.subheader("Three ways to recommend")
for column, (title, text, target) in zip(st.columns(3), (
        ("Content-based", "Talks about the same subject as what you like. Works for new talks "
                          "too.", "content"),
        ("Collaborative", "Talks that people with similar taste added to their favourites. "
                          "Can surprise you.", "collaborative"),
        ("Hybrid", "A blend of both, and the final model of this project.", "hybrid"))):
    with column.container(border=True):
        st.markdown(f"**{title}**")
        st.write(text)
        st.page_link(f"app_pages/{target}.py", label=f"Open {title.lower()}",
                     icon=":material/arrow_forward:")
