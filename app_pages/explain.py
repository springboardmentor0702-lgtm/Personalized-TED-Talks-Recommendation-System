"""Why was this talk recommended? The calculation and the evidence behind one result."""

import pandas as pd
import streamlit as st

from app_pages import common

engine = common.get_engine()
st.title("Why this talk?")

alpha = float(st.session_state.get("alpha", engine.alpha))
result = engine.recommend(alpha=alpha, **common.profile(), **common.filters())
if result.engine == "popular" or not len(result.talks):
    st.info("There is nothing to explain yet. Like a talk, choose a topic or describe your "
            "interests in the sidebar first." if result.engine == "popular" else result.note)
    st.button("Try it with two popular talks", on_click=common.use_example)
else:
    talks = {talk.talk_id: talk for talk in result.talks.itertuples()}
    ranks = {talk_id: rank for rank, talk_id in enumerate(talks, start=1)}
    chosen = st.selectbox("One of your hybrid recommendations", list(talks),
                          format_func=lambda t: f"{ranks[t]}. {talks[t].title}")
    talk = talks[chosen]

    st.subheader("In short")
    for reason in talk.reasons:
        st.markdown(f":material/lightbulb: {common.safe(reason)}")
    if not talk.reasons:
        st.write("No single strong reason: many small similarities add up.")

    st.subheader("The score")
    if result.engine == "content":
        st.info(result.note)
        st.write(f"Score **{talk.score:.2f}**, from the content engine alone.")
    else:
        parts = pd.DataFrame({
            "Engine": ["Content-based", "Collaborative"],
            "Question": ["Is it about what you like?", "Do people with similar taste like it?"],
            "Score": [talk.content_score, talk.collaborative_score],
            "Weight": [1 - alpha, alpha]})
        parts["Score × weight"] = parts["Score"] * parts["Weight"]
        st.dataframe(parts.style.format(precision=2), hide_index=True)
        st.markdown(f"Added together: **{talk.score:.2f}**. Each engine's scores are first "
                    "stretched to 0–1, where 1 is that engine's best talk for you.")

    if st.session_state.liked:
        st.subheader("Compared with each talk you like")
        st.dataframe(
            engine.evidence(chosen, st.session_state.liked).rename(columns={
                "liked_talk": "Talk you like", "similarity": "Content similarity",
                "shared_users": "Users who favourited both",
                "shared_words": "Strongest shared words"}),
            hide_index=True, column_config={"Content similarity":
                                            st.column_config.NumberColumn(format="%.2f")})
        st.caption("Content similarity goes from 0 to 1. Only 5% of random pairs of talks are "
                   "above 0.06.")

    if talk.borrowed:
        st.subheader("How a new talk gets a collaborative score")
        lenders = engine.lenders(chosen)
        st.write(f"Nobody in our user data favourited this talk, so it borrows the scores of its "
                 f"{len(lenders)} most similar talks that do have favourites. The result is then "
                 "stretched to the same range as other talks. The five with the most influence:")
        st.dataframe(lenders.head(5).rename(columns={"talk": "Talk", "weight": "Share"}),
                     hide_index=True, column_config={
                         "Share": st.column_config.NumberColumn(format="percent")})

st.divider()
st.subheader("How the system works")
st.markdown("""
1. **Your profile:** the talks, topics and words you enter in the sidebar.
2. **Preprocessing:** text is cleaned, for example by removing "(Applause)" and common words.
3. **Features:** every transcript becomes numbers with TF-IDF, which gives rare, telling words
   more weight.
4. **Content-based engine:** finds talks whose numbers point in the same direction as yours.
5. **Collaborative engine:** finds hidden tastes in the favourites of real TED users.
6. **Hybrid score and ranking:** blends both scores, sorts all talks and shows the best.
""")
